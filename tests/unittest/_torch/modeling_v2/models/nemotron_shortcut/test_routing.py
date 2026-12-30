# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import AdvancedFeature, MoeLoadBalancer
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, _check_encoder_features
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import (
    WeightLayout,
    build_manifest,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.routing import route
from tensorrt_llm._torch.speculative.utils import update_spec_config_from_model_config
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import (
    KvCacheConfig,
    LoadFormat,
    LoraConfig,
    MoeLoadBalancerConfig,
    MTPDecodingConfig,
    MultimodalConfig,
    PrefillCudaGraphBackend,
    TorchCompileConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only


_REAL_DEVICE_MEMORY_GIB = archs.device_memory_gib


@pytest.fixture(autouse=True)
def _full_hbm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(archs, "device_memory_gib", lambda: 279.8)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "TLLM_DISABLE_MPI",
        "RAY_LOCAL_WORLD_SIZE",
        "FORCE_DETERMINISTIC",
        "FORCE_ALL_REDUCE_DETERMINISTIC",
    ):
        monkeypatch.delenv(var, raising=False)


def _route(
    quant,
    world,
    moe_tp,
    *,
    state="auto",
    stochastic=False,
    rebalance=False,
    tokens_per_block: int = 32,
    max_attention_window: list[int] | None = None,
    enable_locality_domains: bool = False,
    lm_head_output_dtype: str = "auto",
    force_dynamic_quantization: bool = False,
    attn_dp=False,
    allreduce_strategy="AUTO",
    model_allreduce_strategy=AllReduceStrategy.AUTO,
    moe_load_balancer=None,
    lora_config=None,
    capability=(10, 3),
    spec=None,
    settings=None,
    disable_mm_encoder=False,
    attn_backend: str = "TRTLLM",
    torch_compile_config: TorchCompileConfig | None = None,
    prefill_cuda_graph_backend: PrefillCudaGraphBackend = PrefillCudaGraphBackend.DISABLED,
    gpus_per_node: int = 8,
    orchestrator_type: str | None = None,
    enable_return_routed_experts: bool = False,
    mutate=None,
    load_format=None,
    checkpoint_format=None,
    max_batch_size: int | None = None,
    max_num_tokens: int | None = None,
    **recipe,
):
    text_settings = dict(
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        num_attention_heads=8,
        index_topk=2048,
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
        num_nextn_predict_layers=2,
        mtp_use_repeated_layer=True,
        moe_shortcut_disable_mtp=True,
    )
    text_settings.update(settings or {})
    text = NemotronShortcutTextConfig(**text_settings)
    if spec is not None:
        from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
            ShortcutForCausalLM,
        )

        update_spec_config_from_model_config(spec, text, ShortcutForCausalLM)
    model = ModelConfig(
        pretrained_config=text,
        spec_config=spec,
        lora_config=lora_config,
        moe_load_balancer=moe_load_balancer,
        allreduce_strategy=model_allreduce_strategy,
        mapping=Mapping(
            world_size=world,
            tp_size=world,
            moe_tp_size=moe_tp,
            moe_ep_size=world // moe_tp,
            enable_attention_dp=attn_dp,
            gpus_per_node=gpus_per_node,
        ),
        quant_config=QuantConfig(quant_algo=quant, **recipe),
    )
    if quant in (QuantAlgo.MIXED_PRECISION, QuantAlgo.MXFP8):
        layout = WeightLayout.from_config(replace(model, moe_load_balancer=None))
        manifest = build_manifest(layout)
        excluded = []
        mixed_recipe = {"lm_head": QuantConfig(quant_algo="FP8")}
        for name, shape in layout.matrix_shapes().items():
            sources = {key for key, *_ in manifest[name]}
            if name.endswith("_router") or (quant == QuantAlgo.MXFP8 and len(shape) != 3):
                excluded.extend(key.removesuffix(".weight") for key in sources)
            else:
                for key in sources:
                    mixed_recipe[key.rsplit(".", 1)[0]] = QuantConfig(
                        quant_algo="NVFP4", group_size=16
                    )
        model.quant_config.exclude_modules = excluded
        if quant == QuantAlgo.MIXED_PRECISION:
            model.quant_config_dict = mixed_recipe
    if mutate is not None:
        mutate(model)
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        modeling_v2="require",
        disable_mm_encoder=disable_mm_encoder,
        enable_locality_domains=enable_locality_domains,
        attn_backend=attn_backend,
        torch_compile_config=torch_compile_config,
        prefill_cuda_graph_backend=prefill_cuda_graph_backend,
        allreduce_strategy=allreduce_strategy,
        orchestrator_type=orchestrator_type,
        enable_return_routed_experts=enable_return_routed_experts,
        lm_head_output_dtype=lm_head_output_dtype,
        force_dynamic_quantization=force_dynamic_quantization,
        kv_cache_config=KvCacheConfig(
            tokens_per_block=tokens_per_block,
            mamba_ssm_cache_dtype=state,
            mamba_ssm_stochastic_rounding=stochastic,
            enable_kv_pool_rebalance=rebalance,
            max_attention_window=max_attention_window,
        ),
    )
    if (
        load_format is not None
        or checkpoint_format is not None
        or max_batch_size is not None
        or max_num_tokens is not None
    ):
        update = {}
        if load_format is not None:
            update["load_format"] = load_format
        if checkpoint_format is not None:
            update["checkpoint_format"] = checkpoint_format
        if max_batch_size is not None:
            update["max_batch_size"] = max_batch_size
        if max_num_tokens is not None:
            update["max_num_tokens"] = max_num_tokens
        args = args.model_copy(update=update)
    return route(model, args, capability)


@pytest.mark.parametrize(
    "quant,kv,state,world,moe_tp,capability,target",
    [
        (None, None, "auto", 4, 2, (10, 3), "bf16__sm_10x__default"),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            4,
            2,
            (10, 3),
            "nvfp4__sm_10x__default",
        ),
        (QuantAlgo.MXFP8, None, "auto", 4, 2, (10, 3), "mxfp8__sm_10x__default"),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            2,
            2,
            (10, 0),
            "nvfp4__sm_10x__default",
        ),
        (QuantAlgo.MXFP8, None, "auto", 4, 2, (10, 0), "mxfp8__sm_10x__default"),
        (None, None, "auto", 4, 2, (10, 7), "bf16__sm_10x__default"),
        (QuantAlgo.MXFP8, None, "auto", 2, 2, (10, 7), "mxfp8__sm_10x__default"),
        (QuantAlgo.MXFP8, None, "auto", 4, 2, (10, 7), "mxfp8__sm_10x__default"),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            1,
            1,
            (10, 7),
            "nvfp4__sm_10x__default",
        ),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            2,
            2,
            (10, 7),
            "nvfp4__sm_10x__default",
        ),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            4,
            2,
            (10, 7),
            "nvfp4__sm_10x__default",
        ),
        (None, None, "auto", 8, 2, (9, 0), "bf16__sm_90__default"),
        (QuantAlgo.MXFP8, None, "auto", 4, 2, (9, 0), "mxfp8__sm_90__default"),
        (QuantAlgo.MXFP8, None, "auto", 8, 2, (9, 0), "mxfp8__sm_90__default"),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            4,
            2,
            (9, 0),
            "nvfp4__sm_90__default",
        ),
        (
            QuantAlgo.MIXED_PRECISION,
            QuantAlgo.NVFP4,
            "float32",
            8,
            2,
            (9, 0),
            "nvfp4__sm_90__default",
        ),
        (
            QuantAlgo.MIXED_PRECISION,
            None,
            "float32",
            4,
            2,
            (9, 0),
            "nvfp4__sm_90__default",
        ),
    ],
)
def test_qualified_mapping_uses_default(quant, kv, state, world, moe_tp, capability, target):
    cls = _route(quant, world, moe_tp, state=state, kv_cache_quant_algo=kv, capability=capability)
    assert cls.__module__.split(".")[-2] == target


@pytest.mark.parametrize("cap,gpn", [((10, 0), 4), ((10, 3), 4), ((10, 3), 8)])
@pytest.mark.parametrize("attn_dp", [False, True])
@pytest.mark.parametrize("moe_tp", [1, 2, 4, 8])
def test_8gpu_bf16_24_layouts_route(cap: tuple[int, int], gpn: int, attn_dp: bool, moe_tp: int):
    cls = _route(None, 8, moe_tp, attn_dp=attn_dp, capability=cap, gpus_per_node=gpn)
    assert cls.__module__.split(".")[-2] == "bf16__sm_10x__default"


@pytest.mark.parametrize(
    "quant,world,cap,gpn,match",
    [
        (None, 8, (10, 0), 8, "supports only 2x4"),
        (None, 8, (10, 0), 2, "supports only 2x4"),
        (None, 8, (10, 3), 1, "supports only 2x4"),
        (None, 8, (10, 3), 3, "supports only 2x4"),
        (None, 8, (9, 0), 4, "2x4 eight-rank BF16"),
        (None, 4, (10, 0), 4, "requires eight GPUs"),
        (None, 4, (10, 3), 2, "2x4 eight-rank BF16"),
        (QuantAlgo.MXFP8, 4, (10, 3), 2, "2x4 eight-rank BF16"),
        (QuantAlgo.MXFP8, 8, (10, 3), 4, "2x4 eight-rank BF16"),
    ],
)
def test_rejects_unvalidated_8gpu_and_multinode_layouts(quant, world, cap, gpn, match):
    with pytest.raises(NoTarget, match=match):
        _route(quant, world, 2, capability=cap, gpus_per_node=gpn)


@pytest.mark.parametrize("orch", ["ray", "rpc"], ids=["orchestrator_ray", "orchestrator_rpc"])
def test_rejects_8gpu_bf16_non_mpi_orchestrator(monkeypatch, orch):
    with pytest.raises(NoTarget, match="default MPI orchestrator"):
        _route(None, 8, 1, capability=(10, 0), gpus_per_node=4, orchestrator_type=orch)
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    with pytest.raises(NoTarget, match="default MPI orchestrator"):
        _route(None, 8, 1, capability=(10, 3), gpus_per_node=8)


def _mtp(k=None, s=None, c=None, **kw):
    return MTPDecodingConfig(max_draft_len=k, draft_len_schedule=s, max_concurrency=c, **kw)


def _gate(w: int):
    return _mtp(1, acceptance_rate_window_size=w, acceptance_rate_threshold=0.5)


def _lb(n: int | None = None):
    return MoeLoadBalancerConfig(num_slots=n, layer_updates_per_iter=0)


_RELAXED = _mtp(1, use_relaxed_acceptance_for_thinking=True, relaxed_topk=2, relaxed_delta=0.5)


@pytest.mark.parametrize(
    "cap,gpn,kw,match",
    [
        ((10, 0), 4, {"spec": _mtp(1, {1: 1})}, "fixed draft"),
        ((10, 3), 8, {"spec": _mtp(2, {2: 2, 4: 0})}, "fixed draft"),
        ((10, 0), 4, {"spec": _mtp(2, {2: 2, 3: 1})}, "fixed draft"),
        ((10, 3), 8, {"spec": _mtp(1, c=1)}, "fixed draft"),
        ((10, 0), 4, {"spec": _mtp(c=1)}, "fixed draft"),
        ((10, 0), 4, {"attn_dp": True, "spec": _mtp(1, {1: 1})}, "fixed draft"),
        ((10, 3), 8, {"attn_dp": True, "spec": _mtp(c=4)}, "fixed draft"),
        ((10, 0), 4, {"attn_dp": True, "spec": _gate(1)}, "acceptance-rate"),
        ((10, 3), 8, {"spec": _RELAXED}, "use_relaxed_acceptance_for_thinking"),
        ((10, 0), 4, {"enable_return_routed_experts": True}, "enable_return_routed_experts=True"),
        ((10, 0), 4, {"moe_load_balancer": _lb()}, "explicit num_slots"),
        ((10, 3), 8, {"attn_dp": True, "moe_load_balancer": _lb()}, "explicit num_slots"),
    ],
)
def test_rejects_8gpu_bf16_unsupported_options(cap, gpn, kw, match):
    args = {k: v.model_copy(deep=True) if k == "spec" else v for k, v in kw.items()}
    with pytest.raises(NoTarget, match=match):
        _route(None, 8, 1, capability=cap, gpus_per_node=gpn, **args)


@pytest.mark.parametrize(
    "world,moe_tp,cap,gpn,kw",
    [
        (8, 1, (10, 0), 4, {"spec": _mtp(1)}),
        (8, 1, (10, 3), 8, {"attn_dp": True, "spec": _mtp(1)}),
        (8, 1, (10, 3), 8, {"spec": _gate(1)}),
        (8, 1, (10, 0), 4, {"attn_dp": True, "spec": _gate(0)}),
        (8, 1, (10, 0), 4, {"moe_load_balancer": _lb(16)}),
        (8, 8, (10, 3), 8, {"moe_load_balancer": _lb()}),
        (4, 2, (10, 3), 8, {"spec": _mtp(2, {2: 2, 3: 1})}),
        (4, 2, (10, 3), 8, {"spec": _mtp(1, c=1)}),
        (4, 2, (10, 3), 8, {"attn_dp": True, "spec": _mtp(1, {1: 1}), "max_batch_size": 1}),
        (4, 2, (10, 3), 8, {"spec": _RELAXED, "enable_return_routed_experts": True}),
    ],
)
def test_admits_8gpu_fixed_and_4gpu_preserved_options(world, moe_tp, cap, gpn, kw):
    args = {k: v.model_copy(deep=True) if k == "spec" else v for k, v in kw.items()}
    cls = _route(None, world, moe_tp, capability=cap, gpus_per_node=gpn, **args)
    assert cls.__module__.split(".")[-2] == "bf16__sm_10x__default"


@pytest.mark.parametrize("backend", ["VANILLA", "FLASHINFER"])
def test_rejects_unsupported_attention_backend(backend: str) -> None:
    with pytest.raises(NoTarget, match="attn_backend='TRTLLM'"):
        _route(None, 4, 2, attn_backend=backend)


@pytest.mark.parametrize(
    "compile_config,prefill_backend",
    [
        (TorchCompileConfig(), PrefillCudaGraphBackend.DISABLED),
        (None, PrefillCudaGraphBackend.PIECEWISE),
    ],
)
def test_rejects_torch_compile_and_piecewise_prefill(
    compile_config: TorchCompileConfig | None, prefill_backend: PrefillCudaGraphBackend
) -> None:
    with pytest.raises(NoTarget, match="torch_compile_config=None"):
        _route(
            None,
            4,
            2,
            torch_compile_config=compile_config,
            prefill_cuda_graph_backend=prefill_backend,
        )


def test_accepts_breakable_prefill() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
        DecodeTarget,
        PrefillTarget,
    )

    cls = _route(None, 4, 2, prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE)
    assert cls.__module__.split(".")[-2] == "bf16__sm_10x__default"
    nvfp4_mtp = _route(
        QuantAlgo.MIXED_PRECISION,
        4,
        2,
        state="float32",
        kv_cache_quant_algo=QuantAlgo.NVFP4,
        spec=_mtp(1),
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
    )
    assert nvfp4_mtp.__module__.split(".")[-2] == "nvfp4__sm_10x__default"
    vlm_text_only = _route(
        None,
        4,
        2,
        settings={"media_config": {"vision_config": {}, "image_token_id": 1}},
        disable_mm_encoder=True,
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
    )
    assert vlm_text_only.__name__.endswith("ForConditionalGenerationV2")
    vlm_enabled = _route(
        None,
        4,
        2,
        settings=_valid_media_settings(),
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
    )
    assert vlm_enabled.__name__.endswith("ForConditionalGenerationV2")
    vlm_pp2_text_only = _route(
        None,
        8,
        2,
        capability=(9, 0),
        gpus_per_node=8,
        settings=_valid_media_settings(),
        disable_mm_encoder=True,
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
        mutate=_pp2_sm90_mapping,
    )
    assert vlm_pp2_text_only.__name__.endswith("ForConditionalGenerationV2")

    config = ModelConfig(pretrained_config=NemotronShortcutTextConfig())
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
    )
    assert AdvancedFeature.partition_gaps(cls, config, args) == ([], [])
    assert AdvancedFeature.partition_gaps(PrefillTarget, config, args) == ([], [])
    assert AdvancedFeature.partition_gaps(DecodeTarget, config, args) == ([], [])


def _valid_media_settings() -> dict[str, object]:
    return {
        "media_config": {
            "vision_config": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "head_dim": 4,
                "patch_size": 2,
                "image_size": 8,
                "num_channels": 3,
                "hidden_act": "silu",
                "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
            },
            "vision_feature_layer": -1,
            "multimodal_projector_bias": False,
            "projector_hidden_act": "gelu",
            "image_token_id": 1,
        }
    }


def _pp2_sm90_mapping(model: ModelConfig) -> None:
    model.mapping = Mapping(
        world_size=16,
        tp_size=8,
        pp_size=2,
        moe_tp_size=2,
        moe_ep_size=4,
        gpus_per_node=8,
    )


@pytest.mark.parametrize(
    "overrides,match",
    [
        (
            {
                "quant": QuantAlgo.MIXED_PRECISION,
                "moe_tp": 1,
                "moe_load_balancer": MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=1),
            },
            "online expert placement",
        ),
        (
            {"quant": None, "moe_tp": 2, "lora_config": LoraConfig(lora_target_modules=["attn_q"])},
            "LoRA adapters",
        ),
        (
            {
                "quant": None,
                "moe_tp": 2,
                "capability": (9, 0),
                "settings": _valid_media_settings(),
                "mutate": _pp2_sm90_mapping,
            },
            "single pipeline stage",
        ),
    ],
)
def test_rejects_incompatible_breakable_prefill_combinations(
    overrides: dict[str, object],
    match: str,
) -> None:
    opts = dict(overrides)
    quant = opts.pop("quant")
    moe_tp = opts.pop("moe_tp")
    with pytest.raises(NoTarget, match=match):
        _route(
            quant,
            4,
            moe_tp,
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
            **opts,
        )


@pytest.mark.parametrize(
    "quant,kv", [(QuantAlgo.MIXED_PRECISION, QuantAlgo.FP8), (None, QuantAlgo.NVFP4)]
)
def test_rejects_unsupported_quantized_kv(quant, kv):
    with pytest.raises(NoTarget, match="Quantized KV"):
        _route(quant, 4, 2, kv_cache_quant_algo=kv)


@pytest.mark.parametrize("quant,world", [(None, 2), (QuantAlgo.MIXED_PRECISION, 8)])
def test_rejects_unqualified_mapping(quant, world):
    with pytest.raises(NoTarget, match="text decoder mapping"):
        _route(quant, world, 2)


@pytest.mark.parametrize(
    "settings,match",
    [
        ({"head_dim": 96}, "unsupported mixer, residual or expert settings"),
        ({"gdp_conv_kernel": 5}, "unsupported mixer, residual or expert settings"),
        ({"index_topk": 10}, "top-k divisible by four"),
    ],
)
def test_rejects_unsupported_mixer_geometry(settings, match):
    with pytest.raises(NoTarget, match=match):
        _route(None, 4, 2, settings=settings)


def test_rejects_explicit_incompatible_mxfp8_scale_block():
    with pytest.raises(NoTarget, match="32-element scale blocks"):
        _route(QuantAlgo.MXFP8, 4, 2, group_size=64)


def test_rejects_mtp_sampler_with_negative_padding_ids():
    spec = MTPDecodingConfig(max_draft_len=2, use_rejection_sampling=True)
    with pytest.raises(NoTarget, match="token IDs in every draft row"):
        _route(None, 4, 2, spec=spec)


@pytest.mark.parametrize("state,stochastic", [("bfloat16", False), ("float32", True)])
def test_requires_fp32_recurrent_state(state, stochastic):
    with pytest.raises(NoTarget, match="FP32 recurrent state"):
        _route(None, 4, 2, state=state, stochastic=stochastic)


def test_requires_qualified_gpu():
    with pytest.raises(NoTarget, match="SM90, SM100, SM103 or SM107"):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, capability=(8, 9))


@pytest.mark.parametrize(
    "memory_gib,quant,world,attn_dp,expected_dir,match",
    [
        (141.0, None, 4, False, None, "checkpoint requires at least eight GPUs"),
        (141.0, QuantAlgo.MXFP8, 2, False, None, "checkpoint requires at least four GPUs"),
        (
            141.0,
            QuantAlgo.MIXED_PRECISION,
            2,
            False,
            None,
            "checkpoint requires at least four GPUs",
        ),
        (141.0, None, 8, False, "bf16__sm_90__default", None),
        (141.0, QuantAlgo.MXFP8, 4, False, "mxfp8__sm_90__default", None),
        (141.0, QuantAlgo.MIXED_PRECISION, 4, False, "nvfp4__sm_90__default", None),
        (79.6, None, 8, False, None, r"requires 16 GPUs \(PP2 x TP8\).*less than 100 GiB"),
        (
            79.6,
            QuantAlgo.MXFP8,
            4,
            False,
            None,
            "requires at least eight GPUs.*less than 100 GiB",
        ),
        (
            79.6,
            QuantAlgo.MIXED_PRECISION,
            4,
            False,
            None,
            "requires at least eight GPUs.*less than 100 GiB",
        ),
        (79.6, QuantAlgo.MXFP8, 8, False, "mxfp8__sm_90__default", None),
        (79.6, QuantAlgo.MXFP8, 8, True, "mxfp8__sm_90__default", None),
        (79.6, QuantAlgo.MIXED_PRECISION, 8, False, "nvfp4__sm_90__default", None),
        (79.6, QuantAlgo.MIXED_PRECISION, 8, True, "nvfp4__sm_90__default", None),
        (99.9, None, 8, False, None, "less than 100 GiB"),
        (100.0, None, 8, False, "bf16__sm_90__default", None),
        (99.9, QuantAlgo.MXFP8, 4, False, None, "less than 100 GiB"),
        (100.0, QuantAlgo.MXFP8, 4, False, "mxfp8__sm_90__default", None),
    ],
)
def test_sm90_rejects_weights_that_exceed_hbm(
    monkeypatch: pytest.MonkeyPatch,
    memory_gib: float,
    quant: QuantAlgo | None,
    world: int,
    attn_dp: bool,
    expected_dir: str | None,
    match: str | None,
) -> None:
    monkeypatch.setattr(archs, "device_memory_gib", lambda: memory_gib)
    if expected_dir is not None:
        cls = _route(quant, world, 1, attn_dp=attn_dp, capability=(9, 0))
        assert cls.__module__.split(".")[-2] == expected_dir
    else:
        with pytest.raises(NoTarget, match=match):
            _route(quant, world, 1, attn_dp=attn_dp, capability=(9, 0))


def test_sm90_bf16_rejects_attention_dp8() -> None:
    with pytest.raises(NoTarget, match="Unsupported BF16 text decoder mapping"):
        _route(None, 8, 2, attn_dp=True, capability=(9, 0))


def test_sm90_nvfp4_rejects_unaligned_fp8_projection() -> None:
    """SM90 FP8 projections and lm_head must be rejected in routing/planning before allocating."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.weights import (
        Projection,
    )

    def _set_shared_fp8(model: ModelConfig) -> None:
        for key in list(model.quant_config_dict):
            if "shared_experts" in key:
                model.quant_config_dict[key] = QuantConfig(quant_algo="FP8")

    # TP8 with moe_shared_expert_intermediate_size=520 yields local width 65 (not % 16).
    with pytest.raises(NoTarget, match="divisible by 16"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            8,
            2,
            capability=(9, 0),
            settings={"moe_shared_expert_intermediate_size": 520},
            mutate=_set_shared_fp8,
        )

    # TP8 with vocab_size=136 yields local lm_head rows 17 (not % 16).
    with pytest.raises(NoTarget, match="lm_head: local FP8 shape"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            8,
            2,
            capability=(9, 0),
            settings={"vocab_size": 136},
        )

    # Aligned local width 64 (512 / 8) is accepted on SM90.
    cls = _route(
        QuantAlgo.MIXED_PRECISION,
        8,
        2,
        capability=(9, 0),
        settings={"moe_shared_expert_intermediate_size": 512},
        mutate=_set_shared_fp8,
    )
    assert cls.__module__.split(".")[-2] == "nvfp4__sm_90__default"

    # declare() must fail before allocating any parameter for unaligned rows or cols.
    for bad_shape in ((65, 128), (128, 65)):
        weights: dict[str, torch.nn.Parameter] = {}
        proj = Projection("shared_up", "shared_experts.up_proj.weight", "FP8", bad_shape, [])
        with pytest.raises(ValueError, match="divisible by 16"):
            proj.declare(
                weights,
                lambda *s, dtype=torch.bfloat16: torch.nn.Parameter(torch.empty(s, dtype=dtype)),
            )
        assert weights == {}


#: The largest step sizes in the domain of the SM90 chunked prefill recurrence.
_CHUNKED_PREFILL_SIZES = {"max_batch_size": 1024, "max_num_tokens": 32768}
_NVFP4_SM90 = ("ShortcutNvfp4Sm90ForCausalLM", "Nvfp4Sm90Decoder")
_NVFP4_SM90_CHUNKED = ("ShortcutNvfp4Sm90Tp4Adp4ForCausalLM", "Nvfp4Sm90Tp4Adp4Decoder")
#: The GDP geometry of the NVFP4 checkpoint: 40 heads of three Householder updates, with
#: 128-wide keys and 64-wide values. A rank holds 10 heads under attention TP4 and all 40
#: under attention DP4.
_CHECKPOINT_GDP = {
    "gdp_num_heads": 40,
    "gdp_num_groups": 40,
    "gdp_num_householder": 3,
    "gdp_key_head_dim": 128,
    "gdp_head_dim": 64,
}


@pytest.mark.parametrize(
    "world,moe_tp,options,target,decoder",
    [
        (4, 4, {}, *_NVFP4_SM90_CHUNKED),
        (4, 1, {"attn_dp": True}, *_NVFP4_SM90_CHUNKED),
        # The checkpoint with the step sizes of its attention TP4 and DP4 deployments.
        (
            4,
            4,
            {"settings": _CHECKPOINT_GDP, "max_batch_size": 64, "max_num_tokens": 8192},
            *_NVFP4_SM90_CHUNKED,
        ),
        (
            4,
            1,
            {
                "attn_dp": True,
                "settings": _CHECKPOINT_GDP,
                "max_batch_size": 32,
                "max_num_tokens": 4096,
            },
            *_NVFP4_SM90_CHUNKED,
        ),
        (4, 4, {"settings": {"gdp_num_heads": 160, "gdp_num_groups": 160}}, *_NVFP4_SM90_CHUNKED),
        (4, 4, {"settings": {"gdp_num_heads": 164, "gdp_num_groups": 164}}, *_NVFP4_SM90),
        (
            4,
            1,
            {"attn_dp": True, "settings": {"gdp_num_heads": 41, "gdp_num_groups": 41}},
            *_NVFP4_SM90,
        ),
        (4, 4, {"settings": {"gdp_num_householder": 2}}, *_NVFP4_SM90),
        (4, 4, {"settings": {"gdp_head_dim": 128}}, *_NVFP4_SM90),
        (
            4,
            4,
            {
                "settings": {"media_config": {"vision_config": {}, "image_token_id": 1}},
                "disable_mm_encoder": True,
            },
            "ShortcutNvfp4Sm90Tp4Adp4ForConditionalGenerationV2",
            "Nvfp4Sm90Tp4Adp4Decoder",
        ),
        (
            4,
            4,
            {"settings": _valid_media_settings()},
            "ShortcutNvfp4Sm90ForConditionalGenerationV2",
            "Nvfp4Sm90Decoder",
        ),
        (4, 4, {"lora_config": LoraConfig(lora_target_modules=["attn_q"])}, *_NVFP4_SM90),
        (8, 8, {}, *_NVFP4_SM90),
        (8, 1, {"attn_dp": True}, *_NVFP4_SM90),
        (4, 1, {}, *_NVFP4_SM90),
        (4, 4, {"attn_dp": True}, *_NVFP4_SM90),
        (4, 4, {"max_batch_size": 1025}, *_NVFP4_SM90),
        (4, 4, {"max_num_tokens": 32769}, *_NVFP4_SM90),
        (4, 4, {"settings": {"gdp_g_clamp_value": 20.5}}, *_NVFP4_SM90),
    ],
    ids=[
        "tp4",
        "adp4",
        "tp4-checkpoint_recipe",
        "adp4-checkpoint_recipe",
        "tp4-gdp_heads_40_per_rank",
        "tp4-gdp_heads_41_per_rank",
        "adp4-gdp_heads_41",
        "tp4-gdp_num_householder_2",
        "tp4-gdp_head_dim_128",
        "tp4-media_without_encoder",
        "tp4-media_with_encoder",
        "tp4-lora",
        "tp8",
        "dp8",
        "tp4_moe_tp1_ep4",
        "adp4_moe_tp4_ep1",
        "tp4-max_batch_size_1025",
        "tp4-max_num_tokens_32769",
        "tp4-gdp_g_clamp_value_20.5",
    ],
)
def test_sm90_nvfp4_binds_the_chunked_prefill_only_where_declared(
    world: int, moe_tp: int, options: dict[str, object], target: str, decoder: str
) -> None:
    """The NVFP4 SM90 ModelCore binds the chunked prefill recurrence only where its class declares.

    These are attention TP4 with MoE TP4 and attention DP4 with MoE EP4, on one pipeline stage,
    without LoRA adapters and without an encoder tower. Each prefill step also stays in the
    domains of the recurrence and of the GDP prefill layout kernel: the step sizes, the GDP heads
    of a rank and their geometry. The checkpoint stays in them with the step sizes of its
    deployments. Every other deployment that routes to the ModelCore keeps the family recurrence.
    """
    cls = _route(
        QuantAlgo.MIXED_PRECISION,
        world,
        moe_tp,
        capability=(9, 0),
        **{**_CHUNKED_PREFILL_SIZES, **options},
    )
    assert cls.__module__.split(".")[-2] == "nvfp4__sm_90__default"
    assert cls.__name__ == target
    assert getattr(cls, "llm_class", cls).decoder_cls.__name__ == decoder


def _chunked_prefill_serves(
    mapping: Mapping | SimpleNamespace | None = None,
    sizes: dict[str, int] | None = None,
    **settings: object,
) -> bool:
    """`ShortcutNvfp4Sm90Tp4Adp4ForCausalLM.serves` for the text config with `settings`, on
    attention TP4 with MoE TP4 unless `mapping` is given, with the largest step sizes of the
    recurrence unless `sizes` changes them."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.modeling import (
        ShortcutNvfp4Sm90Tp4Adp4ForCausalLM,
    )

    model = ModelConfig(
        pretrained_config=NemotronShortcutTextConfig(gdp_g_clamp_value=20.0, **settings)
    )
    model.mapping = mapping or Mapping(
        world_size=4, tp_size=4, moe_tp_size=4, moe_ep_size=1, gpus_per_node=8
    )
    args = TorchLlmArgs(model="/tmp/dummy_model", **{**_CHUNKED_PREFILL_SIZES, **(sizes or {})})
    return ShortcutNvfp4Sm90Tp4Adp4ForCausalLM.serves(model, args)


def test_sm90_nvfp4_chunked_prefill_class_declines_pipeline_parallelism() -> None:
    """Routing declines SM90 NVFP4 pipeline parallelism, and the class that binds the chunked
    prefill recurrence does not serve it either.

    A `Mapping` with a TP4 layout of `layouts` has world size 4 only on one pipeline stage, as
    `world_size` is `tp_size * pp_size * cp_size`. The stand-in of a mapping below differs from
    TP4 only in its pipeline stages, so `serves` can decline it only for them.
    """

    def pp2_tp4(model: ModelConfig) -> None:
        model.mapping = Mapping(
            world_size=8, tp_size=4, pp_size=2, moe_tp_size=4, moe_ep_size=1, gpus_per_node=8
        )

    with pytest.raises(NoTarget, match="single-node attention TP/DP"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            4,
            capability=(9, 0),
            mutate=pp2_tp4,
            **_CHUNKED_PREFILL_SIZES,
        )
    for pp_size in (1, 2):
        mapping = SimpleNamespace(
            world_size=4,
            tp_size=4,
            pp_size=pp_size,
            enable_attention_dp=False,
            moe_tp_size=4,
            moe_ep_size=1,
        )
        assert _chunked_prefill_serves(mapping) is (pp_size == 1)


def test_sm90_nvfp4_chunked_prefill_class_keeps_the_gdp_pack_domain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The class serves only steps in the domain of `gdp_pack`, the GDP prefill layout kernel that
    its decoder binds: 128-wide keys and at most `MAX_TOKENS` tokens.

    Routing declines other key widths for the whole family. With three updates a token, the row
    bound of the recurrence gives the token bound of `gdp_pack`. So the test calls `serves`, and
    raises the row bound to show the token bound.
    """
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default import (
        modeling as nvfp4_modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_pack import MAX_TOKENS

    assert _chunked_prefill_serves()
    assert not _chunked_prefill_serves(gdp_key_head_dim=64)
    monkeypatch.setattr(nvfp4_modeling, "MAX_ROWS", 4 * nvfp4_modeling.MAX_ROWS)
    assert _chunked_prefill_serves(sizes={"max_num_tokens": MAX_TOKENS})
    assert not _chunked_prefill_serves(sizes={"max_num_tokens": MAX_TOKENS + 1})


def test_sm90_bf16_accepts_16gpu_pp2_tp8(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(archs, "device_memory_gib", lambda: 79.6)
    text = NemotronShortcutTextConfig(
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        num_attention_heads=8,
        index_topk=2048,
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
        num_nextn_predict_layers=2,
        mtp_use_repeated_layer=True,
        moe_shortcut_disable_mtp=True,
    )
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        modeling_v2="require",
        kv_cache_config=KvCacheConfig(mamba_ssm_cache_dtype="auto"),
    )

    def _pp2_model(
        *,
        gpus_per_node: int = 8,
        pp_partition: object = None,
        spec: MTPDecodingConfig | None = None,
        lora_config: LoraConfig | None = None,
    ) -> ModelConfig:
        if spec is not None:
            from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
                ShortcutForCausalLM,
            )

            update_spec_config_from_model_config(spec, text, ShortcutForCausalLM)
        mapping = Mapping(
            world_size=16,
            tp_size=8,
            pp_size=2,
            gpus_per_node=gpus_per_node,
            moe_tp_size=2,
            moe_ep_size=4,
            enable_attention_dp=False,
        )
        mapping.pp_partition = pp_partition
        return ModelConfig(
            pretrained_config=text,
            mapping=mapping,
            quant_config=QuantConfig(quant_algo=None),
            spec_config=spec,
            lora_config=lora_config,
        )

    cls = route(_pp2_model(), args, (9, 0))
    assert cls.__module__.split(".")[-2] == "bf16__sm_90__default"

    # Cross-node TP (gpus_per_node not positive multiple of 8) is rejected.
    for bad_gpus_per_node in (0, 4, 12):
        with pytest.raises(NoTarget, match="single-node"):
            route(_pp2_model(gpus_per_node=bad_gpus_per_node), args, (9, 0))

    # PP2 speculative decoding is rejected until non-last-PP recurrent commit & microbatch isolation land.
    with pytest.raises(NoTarget, match="does not support speculative decoding yet"):
        route(_pp2_model(spec=MTPDecodingConfig(max_draft_len=2)), args, (9, 0))

    # Malformed or mismatched pp_partition is rejected before decoder construction.
    for bad_part in ([3.0, 3.0], [True, 5], [-1, 7], [0, 6], [2, 2], [6]):
        with pytest.raises(NoTarget, match="Invalid pp_partition"):
            route(_pp2_model(pp_partition=bad_part), args, (9, 0))

    # Non-uniform pp_partition + LoRA is rejected (C++ LoraCache splits evenly); uniform is accepted.
    lora = LoraConfig(lora_ckpt_source="hf")
    with pytest.raises(NoTarget, match="uniform pp_partition"):
        route(_pp2_model(pp_partition=[2, 4], lora_config=lora), args, (9, 0))
    cls_lora = route(_pp2_model(pp_partition=[3, 3], lora_config=lora), args, (9, 0))
    assert cls_lora.__module__.split(".")[-2] == "bf16__sm_90__default"


@pytest.mark.parametrize(
    "quant,world", [(None, 4), (QuantAlgo.MXFP8, 2), (QuantAlgo.MIXED_PRECISION, 1)]
)
def test_sm100_rejects_weights_that_exceed_hbm(quant, world):
    with pytest.raises(NoTarget, match="checkpoint requires"):
        _route(quant, world, 1, capability=(10, 0))


@pytest.mark.parametrize(
    "kwargs,requirement",
    [
        ({"rebalance": True}, "enable_kv_pool_rebalance=False"),
        ({"max_attention_window": [128]}, "max_attention_window=None"),
        ({"max_attention_window": [128, 256]}, "max_attention_window=None"),
        ({"enable_locality_domains": True}, "enable_locality_domains=False"),
    ],
)
def test_rejects_unsupported_cache_layout(kwargs, requirement) -> None:
    with pytest.raises(NoTarget, match=requirement):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, **kwargs)


@pytest.mark.parametrize(
    "quant,world,moe_tp,expected_dir,match",
    [
        (None, 4, 2, None, "BF16 Nemotron Shortcut checkpoint requires"),
        (QuantAlgo.MXFP8, 2, 2, None, "MXFP8 Nemotron Shortcut checkpoint requires"),
        (QuantAlgo.MXFP8, 4, 2, "mxfp8__sm_10x__default", None),
        (QuantAlgo.MIXED_PRECISION, 1, 1, None, "NVFP4 Nemotron Shortcut checkpoint requires"),
        (QuantAlgo.MIXED_PRECISION, 2, 2, "nvfp4__sm_10x__default", None),
    ],
)
def test_sm107_parts_under_256gib_take_gb200_layouts(
    monkeypatch: pytest.MonkeyPatch,
    quant: QuantAlgo | None,
    world: int,
    moe_tp: int,
    expected_dir: str | None,
    match: str | None,
) -> None:
    monkeypatch.setattr(archs, "device_memory_gib", lambda: 165.0)
    kv = QuantAlgo.NVFP4 if quant == QuantAlgo.MIXED_PRECISION else None
    options = dict(state="float32" if kv else "auto", kv_cache_quant_algo=kv, capability=(10, 7))
    if expected_dir is not None:
        target = _route(quant, world, moe_tp, **options)
        assert target.__module__.split(".")[-2] == expected_dir
    else:
        with pytest.raises(NoTarget, match=match):
            _route(quant, world, moe_tp, **options)


@pytest.mark.parametrize(
    "memory_gib,admitted",
    [(255.9, False), (256.0, True)],
    ids=["below_256gib", "at_256gib"],
)
def test_sm107_bf16_memory_threshold_boundary(
    monkeypatch: pytest.MonkeyPatch, memory_gib: float, admitted: bool
) -> None:
    monkeypatch.setattr(archs, "device_memory_gib", lambda: memory_gib)
    if admitted:
        target = _route(None, 4, 2, capability=(10, 7))
        assert target.__module__.split(".")[-2] == "bf16__sm_10x__default"
    else:
        with pytest.raises(NoTarget, match="BF16 Nemotron Shortcut checkpoint requires"):
            _route(None, 4, 2, capability=(10, 7))


@pytest.mark.parametrize(
    "memory_gib,gpn,match",
    [
        (165.0, 4, "BF16 Nemotron Shortcut checkpoint requires"),
        (279.8, 4, "2x4 eight-rank BF16"),
        (279.8, 8, "Unsupported BF16 text decoder mapping"),
    ],
    ids=["sub256_2x4", "full256_2x4", "full256_1x8"],
)
def test_sm107_rejects_8gpu_bf16(
    monkeypatch: pytest.MonkeyPatch, memory_gib: float, gpn: int, match: str
) -> None:
    monkeypatch.setattr(archs, "device_memory_gib", lambda: memory_gib)
    with pytest.raises(NoTarget, match=match):
        _route(None, 8, 2, capability=(10, 7), gpus_per_node=gpn)


@pytest.mark.parametrize(
    "quant,world,attn_dp",
    [
        (QuantAlgo.MIXED_PRECISION, 4, False),
        (QuantAlgo.MIXED_PRECISION, 4, True),
        (QuantAlgo.MIXED_PRECISION, 2, False),
        (QuantAlgo.MXFP8, 4, False),
    ],
    ids=["nvfp4-tp4", "nvfp4-dep4", "nvfp4-tp2", "mxfp8-tp4"],
)
def test_sm107_rejects_online_expert_placement(quant: QuantAlgo, world: int, attn_dp: bool) -> None:
    lb = MoeLoadBalancerConfig(num_slots=16 + world, layer_updates_per_iter=1)
    with pytest.raises(NoTarget, match="Online expert placement is not validated on SM"):
        _route(quant, world, 1, attn_dp=attn_dp, capability=(10, 7), moe_load_balancer=lb)


@pytest.mark.parametrize("media", [False, True], ids=["causal_lm", "vlm"])
@pytest.mark.parametrize("requested_dtype", ["auto", "nvfp4"])
def test_sm107_retains_nvfp4_kv_cache_for_nvfp4_target(
    monkeypatch: pytest.MonkeyPatch, media: bool, requested_dtype: str
) -> None:
    from tensorrt_llm._torch.pyexecutor import model_loader

    monkeypatch.setattr(model_loader.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(model_loader, "get_sm_version", lambda: 107)
    settings = {"media_config": {"vision_config": {}, "image_token_id": 1}} if media else None
    target_cls = _route(
        QuantAlgo.MIXED_PRECISION,
        4,
        2,
        kv_cache_quant_algo=QuantAlgo.NVFP4,
        capability=(10, 7),
        settings=settings,
        disable_mm_encoder=media,
    )
    assert getattr(target_cls, "supports_nvfp4_kv_cache", False) is True
    assert not getattr(_route(None, 4, 2, capability=(10, 7)), "supports_nvfp4_kv_cache", False)
    assert not getattr(
        _route(QuantAlgo.MXFP8, 4, 2, capability=(10, 7)), "supports_nvfp4_kv_cache", False
    )

    layer_quant = QuantConfig(quant_algo=QuantAlgo.NVFP4, kv_cache_quant_algo=QuantAlgo.NVFP4)
    model_config = ModelConfig(
        pretrained_config=NemotronShortcutTextConfig(dtype=torch.bfloat16),
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.MIXED_PRECISION, kv_cache_quant_algo=QuantAlgo.NVFP4
        ),
        quant_config_dict={"layer0": layer_quant},
        modeling_v2_target=target_cls,
    )
    model_loader.validate_and_set_kv_cache_quant(model_config, requested_dtype)
    assert model_config.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4
    assert model_config.quant_config_dict["layer0"].kv_cache_quant_algo == QuantAlgo.NVFP4


@pytest.mark.parametrize(
    "quant,world,moe_tp,attn_dp,cap,updates,mtp",
    [
        (QuantAlgo.MIXED_PRECISION, 4, 1, True, (10, 0), 1, False),
        (QuantAlgo.MIXED_PRECISION, 2, 1, False, (10, 3), 1, True),
        (QuantAlgo.MXFP8, 4, 1, False, (10, 0), 1, False),
        (QuantAlgo.MXFP8, 2, 1, False, (10, 3), 1, False),
        (None, 4, 2, False, (10, 3), 0, False),
    ],
    ids=[
        "nvfp4-dep4-sm100",
        "nvfp4-tp2_ep2-mtp",
        "mxfp8-tp4_ep4-sm100",
        "mxfp8-tp2_ep2",
        "bf16-static",
    ],
)
def test_admits_expert_placement(
    quant: QuantAlgo | None,
    world: int,
    moe_tp: int,
    attn_dp: bool,
    cap: tuple[int, int],
    updates: int,
    mtp: bool,
) -> None:
    spec = MTPDecodingConfig(max_draft_len=2) if mtp else None
    ep = world // moe_tp
    placement = list(range(16)) + list(range(ep))
    assignments = {2: placement, 3: placement, 6: placement} if mtp else None
    lb = MoeLoadBalancerConfig(
        num_slots=len(placement),
        layer_updates_per_iter=updates,
        initial_global_assignments=assignments,
    )
    cls = _route(
        quant, world, moe_tp, attn_dp=attn_dp, capability=cap, spec=spec, moe_load_balancer=lb
    )
    config = ModelConfig(
        pretrained_config=NemotronShortcutTextConfig(
            architectures=[NemotronShortcutTextConfig.causal_lm_architecture]
        ),
        mapping=Mapping(
            world_size=world,
            tp_size=world,
            moe_tp_size=moe_tp,
            moe_ep_size=world // moe_tp,
            enable_attention_dp=attn_dp,
        ),
        moe_load_balancer=lb,
    )
    assert MoeLoadBalancer.gap(cls, config, TorchLlmArgs(model="/tmp/dummy_model")) is None


@pytest.mark.parametrize(
    "quant,world,moe_tp,kwargs,match",
    [
        (
            QuantAlgo.MIXED_PRECISION,
            4,
            2,
            {"moe_load_balancer": MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=1)},
            "moe_tensor_parallel_size=1",
        ),
        (
            QuantAlgo.MXFP8,
            4,
            1,
            {
                "attn_dp": True,
                "moe_load_balancer": MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=1),
            },
            "MXFP8 online expert placement",
        ),
        (
            None,
            4,
            1,
            {"moe_load_balancer": MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=1)},
            "host shared-memory capacity",
        ),
        (
            QuantAlgo.MIXED_PRECISION,
            2,
            1,
            {
                "spec": MTPDecodingConfig(max_draft_len=2),
                "moe_load_balancer": MoeLoadBalancerConfig(
                    num_slots=18,
                    layer_updates_per_iter=1,
                    initial_global_assignments={
                        2: list(range(16)) + [0, 1],
                        3: list(range(16)) + [0, 1],
                    },
                ),
            },
            "MTP layer at index 6",
        ),
        (
            QuantAlgo.MIXED_PRECISION,
            2,
            1,
            {
                "load_format": LoadFormat.DUMMY,
                "moe_load_balancer": MoeLoadBalancerConfig(num_slots=18, layer_updates_per_iter=1),
            },
            "load_format=DUMMY",
        ),
        (
            QuantAlgo.MIXED_PRECISION,
            2,
            1,
            {
                "checkpoint_format": "MX",
                "moe_load_balancer": MoeLoadBalancerConfig(num_slots=18, layer_updates_per_iter=1),
            },
            "checkpoint_format=MX",
        ),
    ],
    ids=["moe_tp>1", "mxfp8-attn_dp", "bf16", "mtp-missing-layer", "dummy-load", "mx-load"],
)
def test_rejects_unsupported_online_expert_placement(
    quant: QuantAlgo | None,
    world: int,
    moe_tp: int,
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(NoTarget, match=match):
        _route(quant, world, moe_tp, **kwargs)


def test_rejects_online_layout_outside_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import routing

    monkeypatch.setitem(
        routing._ONLINE_EPLB_LAYOUTS,
        ((10, 3), QuantAlgo.MIXED_PRECISION),
        frozenset({(4, False, 1, 4)}),
    )
    lb = MoeLoadBalancerConfig(num_slots=18, layer_updates_per_iter=1)
    with pytest.raises(NoTarget, match="not validated"):
        _route(QuantAlgo.MIXED_PRECISION, 2, 1, moe_load_balancer=lb, capability=(10, 3))


def test_allreduce_strategy_and_disabled_mm_encoder() -> None:
    for strategy in ("UB", "LOWPRECISION"):
        with pytest.raises(NoTarget, match=f"allreduce_strategy={strategy}"):
            _route(QuantAlgo.MIXED_PRECISION, 4, 2, allreduce_strategy=strategy)
    with pytest.raises(NoTarget, match="allreduce_strategy=UB"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            2,
            allreduce_strategy="AUTO",
            model_allreduce_strategy=AllReduceStrategy.UB,
        )
    # Attention DP and single-rank execution do not run attention-TP all-reduce.
    _route(QuantAlgo.MIXED_PRECISION, 4, 2, attn_dp=True, allreduce_strategy="UB")
    _route(QuantAlgo.MIXED_PRECISION, 1, 1, allreduce_strategy="UB")
    # Multimodal checkpoints keep the VLM class even when disable_mm_encoder=True.
    vlm_cls = _route(
        QuantAlgo.MIXED_PRECISION,
        4,
        2,
        settings={"media_config": {"vision_config": {}, "image_token_id": 1}},
        disable_mm_encoder=True,
    )
    assert vlm_cls.__name__.endswith("ForConditionalGenerationV2")


def test_routed_v2_target_declares_multimodal_feature_gates() -> None:
    target = _route(
        QuantAlgo.MIXED_PRECISION,
        4,
        2,
        settings={"media_config": {"vision_config": {}, "image_token_id": 1}},
        disable_mm_encoder=True,
    )
    assert target.supports_encoder_cache is True

    for multimodal_config in (
        MultimodalConfig(vision_gpu_normalize=True),
        MultimodalConfig(encoder_data_parallel_size=1),
    ):
        config = ModelConfig(
            pretrained_config=NemotronShortcutTextConfig(dtype=torch.bfloat16),
            multimodal_config=multimodal_config,
        )
        _check_encoder_features(config, target)

    cases = [
        (
            MultimodalConfig(encoder_attention_backend={"vision": "TRTLLM"}),
            "attention backend cannot be changed",
        ),
        (
            MultimodalConfig(encoder_attention_backend={"audio": "TRTLLM"}),
            "Unknown encoder",
        ),
    ]
    for multimodal_config, match in cases:
        config = ModelConfig(
            pretrained_config=NemotronShortcutTextConfig(dtype=torch.bfloat16),
            multimodal_config=multimodal_config,
        )
        with pytest.raises(NoTarget, match=match):
            _check_encoder_features(config, target)


def test_encoder_data_parallel_routing_requires_replicated_tower_mapping() -> None:
    vision = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "head_dim": 4,
        "patch_size": 2,
        "image_size": 8,
        "num_channels": 3,
        "hidden_act": "silu",
        "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
    }
    settings = {
        "media_config": {
            "vision_config": vision,
            "vision_feature_layer": -1,
            "multimodal_projector_bias": False,
            "projector_hidden_act": "gelu",
            "image_token_id": 1,
        }
    }

    def encoder_dp(size):
        def mutate(model):
            model.multimodal_config = MultimodalConfig(encoder_data_parallel_size=size)

        return mutate

    cls = _route(
        QuantAlgo.MIXED_PRECISION,
        4,
        2,
        settings=settings,
        mutate=encoder_dp(4),
    )
    assert cls.__name__ == "ShortcutNvfp4ForConditionalGenerationV2"
    with pytest.raises(NoTarget, match="encoder_data_parallel_size == tensor_parallel_size"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            2,
            settings=settings,
            mutate=encoder_dp(2),
        )
    cls = _route(
        QuantAlgo.MIXED_PRECISION,
        4,
        2,
        settings=settings,
        disable_mm_encoder=True,
        mutate=encoder_dp(1),
    )
    assert cls.__name__ == "ShortcutNvfp4ForConditionalGenerationV2"


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"attn_dp": True}, "attention DP over more than two ranks"),
        ({"lora_config": LoraConfig(lora_target_modules=["attn_q"])}, "LoRA"),
        (
            {
                "moe_tp": 1,
                "moe_load_balancer": MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=1),
            },
            "FORCE_DETERMINISTIC=1 does not support online expert placement",
        ),
        (
            {"moe_load_balancer": MoeLoadBalancerConfig(num_slots=18, layer_updates_per_iter=0)},
            "replicated expert placement slots",
        ),
        (
            {"prefill_cuda_graph_backend": PrefillCudaGraphBackend.BREAKABLE},
            "does not support breakable prefill CUDA graphs",
        ),
    ],
)
def test_force_deterministic_rejects_non_batch_invariant_modes(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, object], match: str
) -> None:
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    opts = dict(overrides)
    moe_tp = opts.pop("moe_tp", 2)
    with pytest.raises(NoTarget, match=match):
        _route(QuantAlgo.MIXED_PRECISION, 4, moe_tp, **opts)


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda model: model.quant_config_dict.pop("lm_head"), "calibrated FP8 output head"),
        (
            lambda model: model.quant_config.exclude_modules.append("lm_head"),
            "calibrated FP8 output head",
        ),
        (
            lambda model: setattr(model.pretrained_config, "moe_latent_size", 96),
            "local NVFP4 K=96",
        ),
        (
            lambda model: model.quant_config_dict.update(
                {"unexpected.projection": QuantConfig(quant_algo="NVFP4", group_size=16)}
            ),
            "Unexpected ModelOpt text projection rules",
        ),
        (
            lambda model: model.quant_config_dict.pop(
                "model.language_model.layers.0.mixer.in_proj"
            ),
            "Missing ModelOpt projection recipe",
        ),
        (
            lambda model: setattr(model, "lm_head_output_dtype", torch.float32),
            "explicit lm_head_output_dtype",
        ),
    ],
)
def test_rejects_incomplete_mixed_recipe_before_construction(change, match):
    with pytest.raises(NoTarget, match=match):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, mutate=change)


def test_sm90_rejects_unsupported_indexer_dims_and_mixed_mtp_experts() -> None:
    # Uncompilable index_head_dim (non-power-of-two or < 16) is rejected before Triton compilation.
    for bad_dim in (8, 96):
        with pytest.raises(NoTarget, match="index_head_dim >= 16 and a power of two"):
            _route(None, 8, 2, capability=(9, 0), settings={"index_head_dim": bad_dim})
    # Unsupported tokens_per_block (< 16 or non-power-of-two) is rejected before IndexScores.
    for bad_tpb in (8, 24):
        with pytest.raises(NoTarget, match="tokens_per_block >= 16 and a power of two"):
            _route(None, 8, 2, capability=(9, 0), tokens_per_block=bad_tpb)
    # Non-positive index_topk mutated past config construction is rejected at routing time.
    with pytest.raises(NoTarget, match="positive top-k divisible by four"):
        _route(
            None,
            8,
            2,
            capability=(9, 0),
            mutate=lambda model: setattr(model.pretrained_config, "index_topk", 0),
        )
    # SM90 NVFP4 rejects explicit lm_head_output_dtype from either model_config or llm_args.
    with pytest.raises(NoTarget, match="explicit lm_head_output_dtype"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            2,
            capability=(9, 0),
            mutate=lambda model: setattr(model, "lm_head_output_dtype", torch.float32),
        )
    with pytest.raises(NoTarget, match="explicit lm_head_output_dtype"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            2,
            capability=(9, 0),
            lm_head_output_dtype="float32",
        )
    # SM90 MXFP8 rejects mismatched MTP up/down expert bank formats.
    with pytest.raises(NoTarget, match="must use the same format"):
        _route(
            QuantAlgo.MXFP8,
            4,
            2,
            capability=(9, 0),
            spec=MTPDecodingConfig(max_draft_len=2),
            mutate=lambda model: model.quant_config.exclude_modules.append(
                "model.language_model.mtp.layers.0.block.moe.experts.down_proj"
            ),
        )
    # SM90 NVFP4 rejects local expert banks whose 64-expert dequant chunk exceeds int32 addressing.
    with pytest.raises(NoTarget, match="int32 dequant addressing"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            1,
            capability=(9, 0),
            settings={
                "n_routed_experts": 256,
                "moe_latent_size": 8192,
                "moe_intermediate_size": 8192,
            },
        )

    # SM90 NVFP4 rejects explicit force_dynamic_quantization from either model_config or llm_args.
    with pytest.raises(NoTarget, match="force_dynamic_quantization=True"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            2,
            capability=(9, 0),
            mutate=lambda model: setattr(model, "force_dynamic_quantization", True),
        )
    with pytest.raises(NoTarget, match="force_dynamic_quantization=True"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            2,
            capability=(9, 0),
            force_dynamic_quantization=True,
        )
    # SM90 static EPLB rejects omitted num_slots up front while admitting explicit valid num_slots.
    with pytest.raises(NoTarget, match="explicit moe_config.load_balancer.num_slots"):
        _route(
            None,
            8,
            2,
            capability=(9, 0),
            moe_load_balancer=MoeLoadBalancerConfig(layer_updates_per_iter=0),
        )
    cls_static = _route(
        None,
        8,
        2,
        capability=(9, 0),
        moe_load_balancer=MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=0),
    )
    assert cls_static.__module__.split(".")[-2] == "bf16__sm_90__default"
    # SM90 rejects online EPLB via the real _ONLINE_EPLB_LAYOUTS allowlist.
    online_lb = MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=1)
    for quant in (QuantAlgo.MXFP8, QuantAlgo.MIXED_PRECISION):
        with pytest.raises(NoTarget, match=r"not validated on SM \(9, 0\)"):
            _route(quant, 4, 1, capability=(9, 0), moe_load_balancer=online_lb)


def test_sm90_get_model_defaults_disables_cuda_graphs_for_tight_layouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM90 MXFP8 DP8 and BF16 PP2 default to eager execution without overriding user graphs."""
    import tensorrt_llm.llmapi.llm_args as llm_args_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.modeling import (
        ShortcutBf16Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.multimodal import (
        ShortcutBf16Sm90ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.modeling import (
        ShortcutMxfp8Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.multimodal import (
        ShortcutMxfp8Sm90ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.modeling import (
        ShortcutNvfp4Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.multimodal import (
        ShortcutNvfp4Sm90ForConditionalGenerationV2,
    )
    from tensorrt_llm._torch.models.modeling_utils import resolve_num_mtp_layers
    from tensorrt_llm.llmapi.llm_args import CudaGraphConfig, TorchLlmArgs
    from tensorrt_llm.llmapi.llm_utils import apply_model_defaults_to_llm_args

    # Simulate SM90 directly and avoid cross-test cached is_sm_100f / CPU-only get_sm_version issues.
    monkeypatch.setattr(llm_args_mod, "is_sm_100f", lambda: False)

    def apply(cls: type, **kwargs: object) -> TorchLlmArgs:
        args = TorchLlmArgs(model="/tmp/dummy_model", **kwargs)
        apply_model_defaults_to_llm_args(args, cls.get_model_defaults(args))
        return args

    # SM90 MXFP8 DP8 disables default CUDA graphs on <100 GiB GPUs (text & multimodal), preserves
    # user opt-in, and keeps CUDA graphs enabled on >=100 GiB GPUs (H200).
    with monkeypatch.context() as mp:
        mp.setattr(archs, "device_memory_gib", lambda: 79.6)
        for cls in (ShortcutMxfp8Sm90ForCausalLM, ShortcutMxfp8Sm90ForConditionalGenerationV2):
            dp8 = apply(cls, enable_attention_dp=True, tensor_parallel_size=8)
            assert dp8.cuda_graph_config is None
            assert dp8.kv_cache_config.free_gpu_memory_fraction == 0.6

            for opt_in, want_bs in (
                (CudaGraphConfig(max_batch_size=8), 8),
                (CudaGraphConfig(), None),
                ({}, None),
            ):
                explicit = apply(
                    cls,
                    enable_attention_dp=True,
                    tensor_parallel_size=8,
                    cuda_graph_config=opt_in,
                )
                assert explicit.cuda_graph_config is not None
                if want_bs is not None:
                    assert explicit.cuda_graph_config.max_batch_size == want_bs

    with monkeypatch.context() as mp:
        mp.setattr(archs, "device_memory_gib", lambda: 141.0)
        for cls in (ShortcutMxfp8Sm90ForCausalLM, ShortcutMxfp8Sm90ForConditionalGenerationV2):
            dp8_h200 = apply(cls, enable_attention_dp=True, tensor_parallel_size=8)
            assert dp8_h200.cuda_graph_config is not None
            assert dp8_h200.kv_cache_config.free_gpu_memory_fraction == 0.6

    # get_model_defaults(None) and non-DP8 layouts short-circuit before probing CUDA memory.
    def _fail_device_memory_gib() -> float:
        raise AssertionError("device_memory_gib must not be called")

    with monkeypatch.context() as mp:
        mp.setattr(archs, "device_memory_gib", _fail_device_memory_gib)
        for cls in (ShortcutMxfp8Sm90ForCausalLM, ShortcutMxfp8Sm90ForConditionalGenerationV2):
            assert cls.get_model_defaults(None) == {
                "kv_cache_config": {"free_gpu_memory_fraction": 0.6}
            }
            for kwargs in (
                {"enable_attention_dp": False, "tensor_parallel_size": 8},
                {"enable_attention_dp": True, "tensor_parallel_size": 4},
            ):
                kept = apply(cls, **kwargs)
                assert kept.cuda_graph_config is not None
                assert kept.kv_cache_config.free_gpu_memory_fraction == 0.6
        explicit_off = apply(
            ShortcutMxfp8Sm90ForCausalLM,
            enable_attention_dp=False,
            tensor_parallel_size=8,
            cuda_graph_config=None,
        )
        assert explicit_off.cuda_graph_config is None

    # SM90 BF16 PP2 x TP8 disables default CUDA graphs (text & multimodal) but preserves opt-in.
    for cls in (ShortcutBf16Sm90ForCausalLM, ShortcutBf16Sm90ForConditionalGenerationV2):
        pp2 = apply(cls, pipeline_parallel_size=2, tensor_parallel_size=8)
        assert pp2.cuda_graph_config is None
        assert pp2.kv_cache_config.free_gpu_memory_fraction == 0.6

        for opt_in, want_bs in (
            (CudaGraphConfig(max_batch_size=8), 8),
            (CudaGraphConfig(), None),
            ({}, None),
        ):
            explicit_pp2 = apply(
                cls,
                pipeline_parallel_size=2,
                tensor_parallel_size=8,
                cuda_graph_config=opt_in,
            )
            assert explicit_pp2.cuda_graph_config is not None
            if want_bs is not None:
                assert explicit_pp2.cuda_graph_config.max_batch_size == want_bs

    # SM90 BF16 PP1 TP8 (8xH200) and NVFP4 DP8 (text & multimodal) keep default CUDA graphs on.
    bf16_pp1 = apply(ShortcutBf16Sm90ForCausalLM, pipeline_parallel_size=1, tensor_parallel_size=8)
    assert bf16_pp1.cuda_graph_config is not None
    for cls in (ShortcutNvfp4Sm90ForCausalLM, ShortcutNvfp4Sm90ForConditionalGenerationV2):
        nvfp4_dp8 = apply(cls, enable_attention_dp=True, tensor_parallel_size=8)
        assert nvfp4_dp8.cuda_graph_config is not None
        assert nvfp4_dp8.kv_cache_config.free_gpu_memory_fraction == 0.6
        nvfp4_off = apply(
            cls,
            enable_attention_dp=True,
            tensor_parallel_size=8,
            cuda_graph_config=None,
        )
        assert nvfp4_off.cuda_graph_config is None

    # Routed SM90 V2 composite VLMs forward encoder gates and MTP layer declarations.
    text = NemotronShortcutTextConfig(num_nextn_predict_layers=2, mtp_use_repeated_layer=True)
    for quant, world in (
        (None, 8),
        (QuantAlgo.MXFP8, 4),
        (QuantAlgo.MIXED_PRECISION, 4),
    ):
        vlm = _route(
            quant,
            world,
            2,
            capability=(9, 0),
            settings={"media_config": {"vision_config": {}, "image_token_id": 1}},
            disable_mm_encoder=True,
        )
        assert vlm.__name__.endswith("Sm90ForConditionalGenerationV2")
        assert resolve_num_mtp_layers(text, model_cls=vlm) == 1
        _check_encoder_features(
            ModelConfig(
                pretrained_config=NemotronShortcutTextConfig(dtype=torch.bfloat16),
                multimodal_config=MultimodalConfig(encoder_data_parallel_size=2),
            ),
            vlm,
        )
        with pytest.raises(NoTarget, match="attention backend cannot be changed"):
            _check_encoder_features(
                ModelConfig(
                    pretrained_config=NemotronShortcutTextConfig(dtype=torch.bfloat16),
                    multimodal_config=MultimodalConfig(
                        encoder_attention_backend={"vision": "TRTLLM"}
                    ),
                ),
                vlm,
            )


def test_sm90_tp8_mpi_orchestrator_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM90 single-node TP8 requires MPI unless NCCL or deterministic all-reduce is selected."""
    from tensorrt_llm.functional import AllReduceStrategy

    # Keep synthetic Mapping on MpiTopology in single-process CPU pytest while leaving
    # tensorrt_llm._utils.mpi_disabled() unmocked so route() reads TLLM_DISABLE_MPI directly.
    monkeypatch.setattr("tensorrt_llm.mapping.mpi_disabled", lambda: False)

    for quant in (None, QuantAlgo.MXFP8, QuantAlgo.MIXED_PRECISION):
        with pytest.raises(NoTarget, match="requires MPI or allreduce_strategy=NCCL"):
            _route(quant, 8, 2, capability=(9, 0), gpus_per_node=8, orchestrator_type="ray")
        # MPI-backed RPC stays admitted when MPI is enabled.
        cls_rpc = _route(quant, 8, 2, capability=(9, 0), gpus_per_node=8, orchestrator_type="rpc")
        assert cls_rpc.__module__.split(".")[-2].endswith("__sm_90__default")

    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    for quant in (None, QuantAlgo.MXFP8, QuantAlgo.MIXED_PRECISION):
        with pytest.raises(NoTarget, match="requires MPI or allreduce_strategy=NCCL"):
            _route(quant, 8, 2, capability=(9, 0), gpus_per_node=8)
    with pytest.raises(NoTarget, match="requires MPI or allreduce_strategy=NCCL"):
        _route(None, 8, 2, capability=(9, 0), gpus_per_node=8, orchestrator_type="rpc")
    with pytest.raises(NoTarget, match="requires MPI or allreduce_strategy=NCCL"):
        _route(
            None,
            8,
            2,
            capability=(9, 0),
            gpus_per_node=8,
            allreduce_strategy="NCCL",
            model_allreduce_strategy=AllReduceStrategy.ONESHOT,
        )

    # Explicit NCCL (enum / str / plain int 0), NCCL_SYMMETRIC, deterministic, DP8, TP4, and PP2.
    for kw in (
        {"allreduce_strategy": "NCCL"},
        {"model_allreduce_strategy": AllReduceStrategy.NCCL},
        {"model_allreduce_strategy": 0},
        {"allreduce_strategy": "NCCL_SYMMETRIC"},
    ):
        cls = _route(None, 8, 2, capability=(9, 0), gpus_per_node=8, **kw)
        assert cls.__module__.split(".")[-2] == "bf16__sm_90__default"

    for env_var in ("FORCE_DETERMINISTIC", "FORCE_ALL_REDUCE_DETERMINISTIC"):
        with monkeypatch.context() as mp:
            mp.setenv(env_var, "1")
            cls = _route(None, 8, 2, capability=(9, 0), gpus_per_node=8)
            assert cls.__module__.split(".")[-2] == "bf16__sm_90__default"

    cls_dp8 = _route(QuantAlgo.MXFP8, 8, 1, attn_dp=True, capability=(9, 0), gpus_per_node=8)
    assert cls_dp8.__module__.split(".")[-2] == "mxfp8__sm_90__default"
    cls_tp4 = _route(QuantAlgo.MXFP8, 4, 2, capability=(9, 0), gpus_per_node=8)
    assert cls_tp4.__module__.split(".")[-2] == "mxfp8__sm_90__default"
    cls_pp2 = _route(
        None,
        8,
        2,
        capability=(9, 0),
        gpus_per_node=8,
        mutate=lambda model: setattr(
            model,
            "mapping",
            Mapping(
                world_size=16,
                tp_size=8,
                pp_size=2,
                moe_tp_size=2,
                moe_ep_size=4,
                gpus_per_node=8,
            ),
        ),
    )
    assert cls_pp2.__module__.split(".")[-2] == "bf16__sm_90__default"


@pytest.mark.parametrize(
    "quant,world,moe_tp,pp_size",
    [
        (None, 8, 2, 1),
        (None, 16, 2, 2),
        (QuantAlgo.MXFP8, 4, 2, 1),
        (QuantAlgo.MXFP8, 8, 2, 1),
        (QuantAlgo.MIXED_PRECISION, 4, 2, 1),
        (QuantAlgo.MIXED_PRECISION, 8, 2, 1),
    ],
    ids=["bf16-tp8", "bf16-pp2-tp8", "mxfp8-tp4", "mxfp8-tp8", "nvfp4-tp4", "nvfp4-tp8"],
)
def test_sm90_rejects_return_routed_experts(
    quant: QuantAlgo | None, world: int, moe_tp: int, pp_size: int
) -> None:
    mutate = (
        (
            lambda model: setattr(
                model,
                "mapping",
                Mapping(
                    world_size=16,
                    tp_size=8,
                    pp_size=2,
                    moe_tp_size=2,
                    moe_ep_size=4,
                    gpus_per_node=8,
                ),
            )
        )
        if pp_size == 2
        else None
    )
    with pytest.raises(NoTarget, match="enable_return_routed_experts=True"):
        _route(
            quant,
            8 if pp_size == 2 else world,
            moe_tp,
            capability=(9, 0),
            gpus_per_node=8,
            enable_return_routed_experts=True,
            mutate=mutate,
        )


@pytest.mark.parametrize(
    "quant,world,spec,match",
    [
        (QuantAlgo.MXFP8, 4, _mtp(1, {1: 1}), "fixed draft"),
        (QuantAlgo.MXFP8, 8, _mtp(1, c=1), "fixed draft"),
        (QuantAlgo.MIXED_PRECISION, 4, _mtp(c=1), "fixed draft"),
        (QuantAlgo.MIXED_PRECISION, 8, _mtp(2, {2: 2, 4: 0}), "fixed draft"),
        (QuantAlgo.MXFP8, 8, _gate(1), "acceptance-rate"),
        (QuantAlgo.MIXED_PRECISION, 4, _gate(1), "acceptance-rate"),
    ],
    ids=[
        "mxfp8-dp4-schedule",
        "mxfp8-dp8-max_concurrency",
        "nvfp4-dp4-max_concurrency_bare",
        "nvfp4-dp8-schedule",
        "mxfp8-dp8-acceptance_cutoff",
        "nvfp4-dp4-acceptance_cutoff",
    ],
)
def test_sm90_attention_dp_mtp_rejects_dynamic_draft_length_options(
    quant: QuantAlgo, world: int, spec: MTPDecodingConfig, match: str
) -> None:
    with pytest.raises(NoTarget, match=match):
        _route(
            quant,
            world,
            1,
            attn_dp=True,
            capability=(9, 0),
            gpus_per_node=8,
            spec=spec.model_copy(deep=True),
        )


@pytest.mark.parametrize(
    "quant,world,attn_dp,spec,target",
    [
        (None, 8, False, _mtp(2, {2: 2, 3: 1}), "bf16__sm_90__default"),
        (None, 8, False, _mtp(1, c=1), "bf16__sm_90__default"),
        (None, 8, False, _gate(1), "bf16__sm_90__default"),
        (QuantAlgo.MXFP8, 8, False, _mtp(2, {2: 2, 3: 1}), "mxfp8__sm_90__default"),
        (QuantAlgo.MXFP8, 8, False, _mtp(1, c=1), "mxfp8__sm_90__default"),
        (QuantAlgo.MXFP8, 8, False, _gate(1), "mxfp8__sm_90__default"),
        (QuantAlgo.MIXED_PRECISION, 4, False, _mtp(2, {2: 2, 3: 1}), "nvfp4__sm_90__default"),
        (QuantAlgo.MIXED_PRECISION, 4, False, _mtp(1, c=1), "nvfp4__sm_90__default"),
        (QuantAlgo.MIXED_PRECISION, 4, False, _gate(1), "nvfp4__sm_90__default"),
        (QuantAlgo.MXFP8, 8, True, _mtp(1), "mxfp8__sm_90__default"),
        (QuantAlgo.MXFP8, 8, True, _gate(0), "mxfp8__sm_90__default"),
        (QuantAlgo.MIXED_PRECISION, 4, True, _mtp(1), "nvfp4__sm_90__default"),
        (QuantAlgo.MIXED_PRECISION, 4, True, _gate(0), "nvfp4__sm_90__default"),
    ],
    ids=[
        "bf16-tp8-schedule",
        "bf16-tp8-max_concurrency",
        "bf16-tp8-acceptance_cutoff",
        "mxfp8-tp8-schedule",
        "mxfp8-tp8-max_concurrency",
        "mxfp8-tp8-acceptance_cutoff",
        "nvfp4-tp4-schedule",
        "nvfp4-tp4-max_concurrency",
        "nvfp4-tp4-acceptance_cutoff",
        "mxfp8-dp8-fixed",
        "mxfp8-dp8-cutoff_disabled",
        "nvfp4-dp4-fixed",
        "nvfp4-dp4-cutoff_disabled",
    ],
)
def test_sm90_mtp_admits_attention_tp_dynamic_and_dp_fixed_options(
    quant: QuantAlgo | None,
    world: int,
    attn_dp: bool,
    spec: MTPDecodingConfig,
    target: str,
) -> None:
    cls = _route(
        quant,
        world,
        1 if attn_dp else 2,
        attn_dp=attn_dp,
        capability=(9, 0),
        gpus_per_node=8,
        spec=spec.model_copy(deep=True),
    )
    assert cls.__module__.split(".")[-2] == target


def test_rejects_non_covering_static_expert_placement():
    slots = MoeLoadBalancerConfig(num_slots=8, layer_updates_per_iter=0)
    with pytest.raises(NoTarget, match="must cover every logical expert"):
        _route(None, 4, 2, moe_load_balancer=slots)
    with pytest.raises(NoTarget, match="explicit moe_config.load_balancer.num_slots"):
        _route(None, 4, 2, moe_load_balancer=MoeLoadBalancerConfig(layer_updates_per_iter=0))


_VALID_SMALL_VISION = {
    "vision_config": {
        "model_type": "pixtral",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "head_dim": 4,
        "num_channels": 3,
        "hidden_act": "silu",
        "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
        "image_size": 8,
        "patch_size": 2,
    },
    "vision_feature_layer": -1,
    "multimodal_projector_bias": False,
    "projector_hidden_act": "gelu",
}


@pytest.mark.parametrize(
    ("media_config", "expected_error"),
    [
        pytest.param(
            {
                "vision_config": {"hidden_act": "gelu"},
                "vision_feature_layer": -1,
                "multimodal_projector_bias": False,
                "projector_hidden_act": "gelu",
            },
            "Pixtral axial image tower",
            id="non_silu_activation",
        ),
        pytest.param(
            {
                **_VALID_SMALL_VISION,
                "vision_config": {**_VALID_SMALL_VISION["vision_config"], "image_size": 364},
            },
            "max_call_tokens",
            id="oversized_frame",
        ),
        pytest.param(
            {
                **_VALID_SMALL_VISION,
                "video_temporal_patch_size": 2,
                "separate_video_embedder": False,
            },
            "separate_video_embedder=True",
            id="temporal_without_separate_embedder",
        ),
        pytest.param(
            {**_VALID_SMALL_VISION, "video_temporal_patch_size": 0},
            "positive integer",
            id="non_positive_temporal_patch_size",
        ),
    ],
)
def test_rejects_incompatible_vision_before_encoder_construction(
    media_config: dict, expected_error: str
) -> None:
    with pytest.raises(NoTarget, match=expected_error):
        _route(None, 4, 2, settings={"media_config": media_config})


def test_routes_temporal_video_config() -> None:
    media = {
        **_VALID_SMALL_VISION,
        "video_temporal_patch_size": 2,
        "separate_video_embedder": True,
    }
    vlm_cls = _route(None, 4, 2, settings={"media_config": media})
    assert vlm_cls.__name__.endswith("ForConditionalGenerationV2")


def test_fp16_gdp_state_requires_linear_mtp_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY", raising=False)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    with pytest.raises(NoTarget, match="FP16 GDP recurrent state requires linear MTP"):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, state="float16")
    spec = MTPDecodingConfig(max_draft_len=2)
    target = _route(QuantAlgo.MIXED_PRECISION, 4, 2, state="float16", spec=spec)
    assert target.__name__ == "ShortcutNvfp4ForCausalLM"
    for cap in (archs.SM_90, archs.SM_107):
        with pytest.raises(NoTarget, match="FP16 GDP recurrent state requires linear MTP"):
            _route(QuantAlgo.MIXED_PRECISION, 4, 2, state="float16", spec=spec, capability=cap)
    # Unmet static GDP replay geometry must be rejected at routing with the field named.
    for overrides, field_name in (
        ({"gdp_conv_kernel": 3}, "gdp_conv_kernel=3"),
        ({"gdp_num_householder": 2}, "gdp_num_householder=2"),
        ({"gdp_head_dim": 32}, "gdp_head_dim=32"),
    ):
        with pytest.raises(NoTarget, match=field_name):
            _route(
                QuantAlgo.MIXED_PRECISION,
                4,
                2,
                state="float16",
                spec=spec,
                settings=overrides,
            )
    # Plain TP acceptance-rate cutoffs (both threshold=0.0 and >0) stay replay-eligible via T=1.
    for threshold in (0.0, 0.5):
        cutoff_spec = MTPDecodingConfig(
            max_draft_len=2, acceptance_rate_window_size=16, acceptance_rate_threshold=threshold
        )
        assert (
            _route(QuantAlgo.MIXED_PRECISION, 4, 2, state="float16", spec=cutoff_spec).__name__
            == "ShortcutNvfp4ForCausalLM"
        )
    # Attention-DP with threshold=0.0 stays replay-eligible while threshold>0 remains rejected.
    dp_zero_cutoff = MTPDecodingConfig(
        max_draft_len=2, acceptance_rate_window_size=4, acceptance_rate_threshold=0.0
    )
    assert (
        _route(
            QuantAlgo.MIXED_PRECISION, 4, 1, attn_dp=True, state="float16", spec=dp_zero_cutoff
        ).__name__
        == "ShortcutNvfp4ForCausalLM"
    )
    sched_spec = MTPDecodingConfig(max_draft_len=2, draft_len_schedule={4: 2, 8: 1})
    with pytest.raises(NoTarget, match="FP16 GDP recurrent state requires linear MTP"):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, state="float16", spec=sched_spec)
    monkeypatch.setenv("TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY", "0")
    with pytest.raises(NoTarget, match="FP16 GDP recurrent state requires linear MTP"):
        _route(QuantAlgo.MIXED_PRECISION, 4, 2, state="float16", spec=spec)


def test_sm103_attention_dp_mtp_requires_equal_reachable_draft_widths() -> None:
    # Threshold 0.0 never triggers SpeculationGate, so window=1 with threshold=0.0 stays admitted.
    ok_zero_thresh = _mtp(2, acceptance_rate_window_size=1, acceptance_rate_threshold=0.0)
    cls = _route(
        QuantAlgo.MIXED_PRECISION, 4, 1, attn_dp=True, capability=(10, 3), spec=ok_zero_thresh
    )
    assert cls.__name__ == "ShortcutNvfp4ForCausalLM"

    # Active threshold > 0 can disable drafting on one rank alone and deadlock the DP gather.
    bad_cutoff = _mtp(2, acceptance_rate_window_size=1, acceptance_rate_threshold=0.5)
    with pytest.raises(NoTarget, match="acceptance-rate"):
        _route(QuantAlgo.MIXED_PRECISION, 4, 1, attn_dp=True, capability=(10, 3), spec=bad_cutoff)

    # Plain TP retains active cutoffs and variable schedules because all ranks share the batch.
    assert (
        _route(
            QuantAlgo.MIXED_PRECISION, 4, 2, attn_dp=False, capability=(10, 3), spec=bad_cutoff
        ).__name__
        == "ShortcutNvfp4ForCausalLM"
    )

    # Schedules constant over 1..max_batch_size are admitted; diverging schedules are rejected.
    const_sched = _mtp(2, {16: 2})
    assert (
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            1,
            attn_dp=True,
            capability=(10, 3),
            spec=const_sched,
            max_batch_size=16,
        ).__name__
        == "ShortcutNvfp4ForCausalLM"
    )
    with pytest.raises(NoTarget, match="constant reachable draft length"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            1,
            attn_dp=True,
            capability=(10, 3),
            spec=_mtp(2, {8: 2}),
            max_batch_size=16,
        )
    with pytest.raises(NoTarget, match="constant reachable draft length"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            1,
            attn_dp=True,
            capability=(10, 3),
            spec=_mtp(2, {4: 2, 16: 1}),
            max_batch_size=16,
        )


def test_draft_moe_dtype_nvfp4_routing_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    spec_nvfp4 = MTPDecodingConfig(max_draft_len=2, draft_moe_dtype="nvfp4")
    cls = _route(QuantAlgo.MIXED_PRECISION, 4, 2, capability=(10, 3), spec=spec_nvfp4)
    assert cls.__name__ == "ShortcutNvfp4ForCausalLM"
    for quant, cap in (
        (None, (10, 3)),
        (QuantAlgo.MXFP8, (10, 3)),
        (QuantAlgo.MIXED_PRECISION, (9, 0)),
    ):
        with pytest.raises(NoTarget, match="draft_moe_dtype='nvfp4'"):
            _route(quant, 4, 2, capability=cap, spec=spec_nvfp4.model_copy(deep=True))
    with pytest.raises(NoTarget, match="draft_moe_dtype='nvfp4'"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            1,
            capability=(10, 3),
            spec=spec_nvfp4.model_copy(deep=True),
            moe_load_balancer=MoeLoadBalancerConfig(num_slots=16, layer_updates_per_iter=1),
        )
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    with pytest.raises(NoTarget, match="draft_moe_dtype='nvfp4'"):
        _route(
            QuantAlgo.MIXED_PRECISION,
            4,
            2,
            capability=(10, 3),
            spec=spec_nvfp4.model_copy(deep=True),
        )


def test_served_archs_sets_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    assert {f"sm_{a}{b}" for a, b in archs.SERVED} == {arch.value for arch in archs.SERVED_ARCHS}
    assert archs.SERVED_SMS == tuple(a * 10 + b for a, b in sorted(archs.SERVED))
    assert {f"sm_{a}{b}" for a, b in archs.SM10X} == {arch.value for arch in archs.SM10X_ARCHS}
    assert archs.SM10X_SMS == tuple(a * 10 + b for a, b in sorted(archs.SM10X))
    assert set(archs.SM10X_SMS) <= set(archs.SERVED_SMS)
    assert set(archs.BF16_FOUR_RANK_SMS) <= set(archs.SM10X_SMS)
    assert archs.MIN_SM90_FULL_LAYOUT_GIB == 100
    assert archs.served(archs.SM_90) and archs.served(archs.SM_107) and not archs.served((8, 9))
    assert archs.sm10x_served(archs.SM_107) and not archs.sm10x_served(archs.SM_90)
    assert archs.served_names() == "SM90, SM100, SM103 or SM107"
    assert archs.sm10x_names() == "SM100, SM103 or SM107"
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        assert _REAL_DEVICE_MEMORY_GIB() is None
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        assert _REAL_DEVICE_MEMORY_GIB() is None


def test_shortcut_text_config_defaults_architectures() -> None:
    assert NemotronShortcutTextConfig().architectures == [
        NemotronShortcutTextConfig.causal_lm_architecture
    ]
    assert NemotronShortcutTextConfig(architectures=[]).architectures == []


@pytest.mark.parametrize(
    ("num_layers", "repeated", "expected_declared", "expected_spec_layers", "expect_eagle"),
    [
        (2, True, 1, 1, True),
        (2, False, None, 2, False),
        (0, True, None, None, False),
    ],
    ids=["repeated_shared_layer", "unshared_layers", "zero_layers"],
)
def test_num_mtp_layers_declaration(
    num_layers: int,
    repeated: bool,
    expected_declared: int | None,
    expected_spec_layers: int | None,
    expect_eagle: bool,
) -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import ShortcutForCausalLM
    from tensorrt_llm._torch.models.modeling_utils import resolve_num_mtp_layers

    text = NemotronShortcutTextConfig(
        num_nextn_predict_layers=num_layers,
        mtp_use_repeated_layer=repeated,
    )
    assert resolve_num_mtp_layers(text, model_cls=ShortcutForCausalLM) == expected_declared

    if num_layers > 0:
        spec = MTPDecodingConfig(max_draft_len=num_layers)
        update_spec_config_from_model_config(spec, text, target_model_cls=ShortcutForCausalLM)
        assert spec.num_nextn_predict_layers == expected_spec_layers
        assert spec.spec_dec_mode.is_mtp_eagle_one_model() is expect_eagle
        assert spec.max_draft_len == num_layers
