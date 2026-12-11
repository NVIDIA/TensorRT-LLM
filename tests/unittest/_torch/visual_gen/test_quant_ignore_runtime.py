# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed Transformer routing, native path ownership, and compiled replay selection."""

from copy import copy
from unittest.mock import patch

import pytest
import torch
from test_common.visual_gen_quantization import (
    ToyDiT,
    assert_quantization_routes,
    make_toy_quant_pipeline,
    observe_quantization_paths,
)
from torch import nn

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunner, CUDAGraphRunnerConfig
from tensorrt_llm._torch.visual_gen.offloading import ModuleOffloadManager
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
    fixed_quant_config,
)
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    LinearQuantConfig,
    ParallelConfig,
    QuantAttentionConfig,
)


class _TinyModel(ToyDiT):
    def __init__(self, config):
        super().__init__(block_count=1, model_config=config)
        self._has_stage2 = False

    def post_load_weights(self):
        pass


class _TinyPipeline(BasePipeline):
    def _init_transformer(self):
        self.transformer = _TinyModel(self.pipeline_config.model_configs["transformer"])

    def load_weights(self, weights):
        with torch.no_grad():
            for block in self.transformer.blocks:
                block.linear.weight.copy_(weights)


class _MultiTinyPipeline(_TinyPipeline):
    @property
    def transformer_components(self):
        return list(self.pipeline_config.model_configs)

    def _init_transformer(self):
        for name, config in self.pipeline_config.model_configs.items():
            setattr(self, name, _TinyModel(config))


def _config(linear=(0, 1), attention=(0, 2)):
    return DiffusionPipelineConfig(
        cuda_graph={"enable": False},
        model_configs={
            "transformer": DiffusionModelConfig(
                component_name="transformer",
                attention_metadata_state={},
                quant_config=LinearQuantConfig(quant_algo="FP8", ignore_steps=list(linear)),
                dynamic_weight_quant=True,
                attention=AttentionConfig(
                    backend="CUTEDSL",
                    quant_attention_config=QuantAttentionConfig(
                        qk_dtype="nvfp4", v_dtype="fp8", ignore_steps=list(attention)
                    ),
                ),
            )
        },
    )


@pytest.mark.cpu_only
def test_ulysses_ce_context_is_shared_within_pipeline_but_not_between_pipelines() -> None:
    config = _config(linear=(0,), attention=())
    config.parallel = ParallelConfig(ulysses_size=2, ulysses_head_plan="auto")
    config.model_configs["transformer_2"] = config.model_configs["transformer"].model_copy()
    first = _MultiTinyPipeline(config)
    second = _MultiTinyPipeline(config)

    for pipeline in (first, second):
        for _, model in pipeline.transformer_quant_models():
            assert (
                model.model_config.attention_metadata_state["_ulysses_ce_context"]
                is pipeline._ulysses_ce_context
            )
    assert first._ulysses_ce_context is not second._ulysses_ce_context
    assert "_ulysses_ce_context" not in (
        config.model_configs["transformer"].attention_metadata_state or {}
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("with_state", [False, True])
def test_default_head_plan_preserves_attention_metadata_state(with_state: bool) -> None:
    config = _config(linear=(), attention=())
    state = {"existing_cache": {}} if with_state else None
    config.model_configs["transformer"].attention_metadata_state = state
    pipeline = _TinyPipeline(config)

    assert pipeline._ulysses_ce_context is None
    assert pipeline.transformer.model_config.attention_metadata_state is state
    assert pipeline.pipeline_config.primary_model_config.attention_metadata_state is state
    pipeline.post_load_weights()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "linear,attention,count", [((), (), 1), ((0,), (), 2), ((), (0,), 1), ((0, 1), (0, 2), 2)]
)
def test_fixed_transformer_paths_preserve_executed_precision(linear, attention, count):
    config = _config(linear=linear, attention=attention)
    # Diffusers also discovers non-Transformer component configs.
    config.model_configs["text_encoder"] = config.model_configs["transformer"].model_copy()
    pipeline = _TinyPipeline(config)
    assert set(pipeline._transformer_quant_schedules) == {"transformer"}
    models = list(pipeline.transformer_quant_models())
    assert len(models) == count
    observed = (
        pipeline._transformer_quant_dispatchers["transformer"] if linear else pipeline.transformer
    )
    with observe_quantization_paths(observed) as trace:
        for step in range(4):
            trace.step = step
            pipeline._publish_denoise_step((step, 4))
            state = pipeline.transformer.model_config.attention_metadata_state
            if attention:
                assert state["bf16_attention_metadata_state"]["denoise_step"] == (step, 4)
            pipeline.transformer(torch.randn(1, 8, 128, dtype=torch.bfloat16))
    assert_quantization_routes(
        trace,
        {
            (step, f"blocks.0.{name}", kind): "bf16" if step in ignored else "quantized"
            for step in range(4)
            for name, kind, ignored in (
                ("linear", "linear", linear),
                ("attention", "attention", attention),
            )
        },
    )
    for _, model in models:
        recipe = model.model_config.attention.quant_attention_config
        assert recipe.ignore_steps == list(attention)
        assert all("_unquantized_weight" not in module._buffers for module in model.modules())


@pytest.mark.cpu_only
def test_fixed_config_preserves_resolved_activation_and_loading_settings():
    original = _config().model_configs["transformer"]
    original.force_dynamic_quantization = False
    original.quant_config.group_size = 128
    fixed = fixed_quant_config(original, False)
    assert fixed.dynamic_weight_quant
    assert not fixed.force_dynamic_quantization
    assert fixed.quant_config.group_size == 128
    assert original.quant_config.ignore_steps == [0, 1]
    bf16 = fixed_quant_config(original, True)
    assert bf16.quant_config.quant_algo is None
    assert not bf16.dynamic_weight_quant and not bf16.force_dynamic_quantization
    assert bf16.attention.quant_attention_config is not None
    assert fixed.attention_metadata_state is not bf16.attention_metadata_state


@pytest.mark.cpu_only
def test_multiple_components_keep_unquantized_component_single_instance():
    config = _config()
    config.model_configs["transformer_2"] = DiffusionModelConfig(component_name="transformer_2")
    pipeline = _MultiTinyPipeline(config)
    secondary = pipeline.transformer_2
    assert len(pipeline._transformer_quant_dispatchers["transformer"].variants) == 2
    assert "transformer_2" not in pipeline._transformer_quant_dispatchers
    selected = set()
    for step in range(4):
        pipeline._publish_denoise_step((step, 4))
        selected.add(id(pipeline.transformer))
        assert pipeline.transformer_2 is secondary
        assert secondary.model_config.quant_config.quant_algo is None
        assert secondary.model_config.attention.quant_attention_config is None
    assert len(selected) == 2
    pipeline._publish_denoise_step(None)
    with patch("torch.compile", side_effect=lambda model, **kwargs: model) as compile_model:
        pipeline.torch_compile()
        assert compile_model.call_count == 3


@pytest.mark.cpu_only
@pytest.mark.parametrize("step_ignore", [False, True])
def test_pipeline_hooks_visit_models_without_repeating_shared_components(step_ignore):
    shared_events = []

    class Pipeline(_TinyPipeline):
        def post_load_weights(self):
            super().post_load_weights()
            shared_events.append("post_load_weights")

        def torch_compile(self):
            super().torch_compile()
            self.vae = torch.compile(self.vae)

    config = _config() if step_ignore else _config(linear=(), attention=())
    pipeline = Pipeline(config)
    pipeline.vae = nn.Identity()
    original_models = dict(pipeline.transformer_quant_models())
    vae = pipeline.vae
    with patch.object(_TinyModel, "post_load_weights", autospec=True) as post_load:
        pipeline.post_load_weights()
    assert {id(call.args[0]) for call in post_load.call_args_list} == {
        id(model) for model in original_models.values()
    }
    assert post_load.call_count == len(original_models)
    assert shared_events == ["post_load_weights"]

    with patch("torch.compile", side_effect=lambda model, **kwargs: copy(model)) as compile_model:
        pipeline.torch_compile()
    assert {id(call.args[0]) for call in compile_model.call_args_list} == {
        id(vae),
        *(id(model) for model in original_models.values()),
    }
    assert compile_model.call_count == len(original_models) + 1
    assert pipeline.vae is not vae
    for name, compiled in pipeline.transformer_quant_models():
        assert compiled is not original_models[name]
        assert pipeline.get_submodule(name) is compiled
    if step_ignore:
        dispatcher = pipeline._transformer_quant_dispatchers["transformer"]
        for step in range(4):
            pipeline._publish_denoise_step((step, 4))
            assert pipeline.transformer is dispatcher.select(step)
            assert pipeline.transformer not in original_models.values()
        pipeline._publish_denoise_step(None)
    assert pipeline.pipeline_config is config


@pytest.mark.cpu_only
@pytest.mark.parametrize("fail", [False, True])
def test_quant_context_restores_state_and_lifecycle_visits_each_model_once(fail):
    config = _config()
    config.cuda_graph.enable = True
    config.model_configs["transformer_2"] = DiffusionModelConfig(component_name="transformer_2")
    pipeline = _MultiTinyPipeline(config)
    pipeline._publish_denoise_step((0, 4))
    previous = {name: getattr(pipeline, name) for name in pipeline.transformer_components}
    schedules = {
        name: dispatcher.schedule
        for name, dispatcher in pipeline._transformer_quant_dispatchers.items()
    }

    def visit():
        with pipeline.transformer_quant_context(True):
            fixed = pipeline.transformer.model_config
            assert pipeline.pipeline_config.model_configs["transformer"] is fixed
            for field in (
                "quant_config",
                "quant_config_dict",
                "dynamic_weight_quant",
                "force_dynamic_quantization",
                "attention",
            ):
                assert getattr(pipeline.pipeline_config, field) is getattr(fixed, field)
            assert fixed.quant_config.quant_algo is None
            assert fixed.attention.quant_attention_config.ignore_steps == [0, 2]
            if fail:
                raise RuntimeError("stop")

    if fail:
        with pytest.raises(RuntimeError, match="stop"):
            visit()
    else:
        visit()
    assert pipeline.pipeline_config is config
    for name, dispatcher in pipeline._transformer_quant_dispatchers.items():
        assert getattr(pipeline, name) is previous[name]
        assert dispatcher.schedule is schedules[name]
    components = pipeline.all_offload_pipeline_components()
    blocks = [model.blocks for _, model in pipeline.transformer_quant_models("transformer")]
    assert len(components["transformer"]) == len(blocks)
    assert {id(group) for group in components["transformer"]} == {id(group) for group in blocks}
    assert all(getattr(pipeline, name) is model for name, model in previous.items())
    assert pipeline.pipeline_config is config
    assert set(pipeline._cuda_graph_runners) == {
        "transformer_quantized",
        "transformer_bf16",
        "transformer_2",
    }
    assert all(getattr(pipeline, name) is model for name, model in previous.items())
    assert pipeline.pipeline_config is config


@pytest.mark.cpu_only
def test_warmup_visits_every_path_even_when_first_steps_have_the_same_state():
    pipeline = _TinyPipeline(_config(linear=(10,), attention=(11,)))
    visited = set()

    def warmup(*args):
        for step, _ in pipeline._profile_denoise_steps(range(2)):
            visited.add(
                (
                    id(pipeline.transformer),
                    pipeline.transformer.model_config.attention_metadata_state[
                        "attention_quant_ignored"
                    ],
                )
            )

    pipeline._is_warmup = True
    with patch.object(pipeline, "_run_warmup", warmup), patch("torch.cuda.synchronize"):
        pipeline._run_warmup_pass([(8, 8, 1)], 2)
    dispatcher = pipeline._transformer_quant_dispatchers["transformer"]
    assert visited == {
        (id(dispatcher.variants[dispatcher.variant_name(linear_ignored)]), attention_ignored)
        for linear_ignored, attention_ignored in dispatcher.schedule.warmup_keys
    }
    assert pipeline._forced_quant_ignore_key is None
    pipeline._is_warmup = False
    with pytest.raises(ValueError, match="out-of-range"):
        list(pipeline._profile_denoise_steps(range(2)))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "component,kind", [("transformer", "linear"), ("transformer_2", "attention")]
)
def test_quant_ignore_steps_reject_out_of_range_indices_and_reset(component, kind):
    config = _config(
        linear=(4,) if kind == "linear" else (), attention=(4,) if kind == "attention" else ()
    )
    if component == "transformer_2":
        config.model_configs[component] = config.model_configs["transformer"].model_copy(
            update={"component_name": component}
        )
        config.model_configs["transformer"] = DiffusionModelConfig(component_name="transformer")
    pipeline = _MultiTinyPipeline(config)
    pipeline._publish_denoise_step((4, 5))
    field = "quant_config" if kind == "linear" else "attention_config.quant_attention_config"
    with pytest.raises(ValueError, match="out-of-range") as error:
        next(pipeline._profile_denoise_steps(range(4)))
    assert f"{field}.ignore_steps" in str(error.value)
    assert component in str(error.value)
    assert "[4]" in str(error.value) and "4 steps" in str(error.value)
    assert all(
        model.model_config.attention_metadata_state["denoise_step"] is None
        for _, model in pipeline.transformer_quant_models()
    )
    assert list(pipeline._profile_denoise_steps(range(5))) == list(enumerate(range(5)))


@pytest.mark.cpu_only
@pytest.mark.parametrize("as_iterator", [False, True])
def test_quant_ignore_steps_accept_last_step_for_repeated_requests(as_iterator):
    pipeline = _TinyPipeline(_config(linear=(3,), attention=(0, 3)))
    first = pipeline.transformer
    for _ in range(2):
        timesteps = iter(range(4)) if as_iterator else range(4)
        for step, _ in pipeline._profile_denoise_steps(timesteps):
            dispatcher = pipeline._transformer_quant_dispatchers["transformer"]
            assert pipeline.transformer is dispatcher.select(step)
            assert pipeline.transformer.model_config.attention_metadata_state["denoise_step"] == (
                step,
                4,
            )
        assert pipeline.transformer is first
    with pytest.raises(RuntimeError, match="stop"):
        for _ in pipeline._profile_denoise_steps(range(4)):
            raise RuntimeError("stop")
    assert pipeline.transformer is first


@pytest.mark.cpu_only
def test_multistage_exclusions_preserve_local_steps():
    linear, attention = (7, 9), (8, 10)
    pipeline = _TinyPipeline(_config(linear=linear, attention=attention))
    dispatcher = pipeline._transformer_quant_dispatchers["transformer"]
    original_model = pipeline.transformer
    inputs = torch.randn(1, 8, 128, dtype=torch.bfloat16)
    with observe_quantization_paths(dispatcher) as trace:
        for _ in range(2):
            for offset, count in ((0, 8), (8, 3)):
                with pipeline.transformer_quant_stage(ignore_steps_offset=offset):
                    for local_step in range(count):
                        pipeline._publish_denoise_step((local_step, count))
                        step = offset + local_step
                        assert pipeline.transformer.model_config.attention_metadata_state[
                            "denoise_step"
                        ] == (local_step, count)
                        trace.step = step
                        pipeline.transformer(inputs)
                    pipeline._publish_denoise_step(None)
                assert pipeline.transformer is original_model
                assert all(
                    model.model_config.attention_metadata_state["denoise_step"] is None
                    for _, model in dispatcher.models()
                )
    assert_quantization_routes(
        trace,
        {
            (step, f"blocks.0.{name}", kind): "bf16" if step in ignored else "quantized"
            for step in range(11)
            for name, kind, ignored in (
                ("linear", "linear", linear),
                ("attention", "attention", attention),
            )
        },
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("kind", ["linear", "attention"])
def test_refinement_exclusions_validate_local_range_and_restore(kind):
    pipeline = _TinyPipeline(
        _config(
            linear=(11,) if kind == "linear" else (), attention=(11,) if kind == "attention" else ()
        )
    )
    original_schedules = pipeline._transformer_quant_schedules
    with (
        pipeline.transformer_quant_stage(ignore_steps_offset=8),
        pytest.raises(ValueError, match="3 steps"),
    ):
        next(pipeline._profile_denoise_steps(range(3)))
    assert pipeline._quant_ignore_step_offset == 0
    assert pipeline._transformer_quant_schedules is original_schedules


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("algorithm", ["FP8_BLOCK_SCALES", "NVFP4"])
def test_native_linear_instances_keep_fusions_and_survive_offload(algorithm):
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
    from tensorrt_llm._torch.visual_gen.quantization import loader as weight_loader
    from tensorrt_llm._utils import get_sm_version

    if get_sm_version() not in (100, 103):
        pytest.skip("Representative quantized layouts require Blackwell")

    class Model(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.model_config = config
            self.mlp = GatedMLP(
                hidden_size=128,
                intermediate_size=128,
                bias=False,
                dtype=torch.bfloat16,
                config=config,
                use_cute_dsl_blockscaling_mm=algorithm == "NVFP4",
            )
            self.mlp.down_proj.all_reduce.register_buffer("routing_workspace", torch.empty(1))

        def post_load_weights(self):
            for layer in (self.mlp.gate_up_proj, self.mlp.down_proj):
                layer.post_load_weights()

    class Pipeline(_TinyPipeline):
        def _init_transformer(self):
            self.transformer = Model(self.pipeline_config.model_configs["transformer"])

        def load_weights(self, weights):
            loader = weight_loader.DynamicLinearWeightLoader(self.transformer.model_config)
            # Short checkpoint aliases deliberately differ from registered module paths.
            loader.load_linear_weights(self.transformer.mlp.gate_up_proj, "gate_up", weights[:2])
            loader.load_linear_weights(self.transformer.mlp.down_proj, "down", weights[2:])

    config = _config()
    model_config = config.model_configs["transformer"]
    (
        model_config.quant_config,
        model_config.quant_config_dict,
        model_config.dynamic_weight_quant,
        model_config.force_dynamic_quantization,
    ) = DiffusionPipelineConfig._resolve_quant_config(
        LinearQuantConfig(quant_algo=algorithm, ignore_steps=[0, 1]), None
    )
    with torch.device("cuda"):
        pipeline = Pipeline(config)
        weights = [{"weight": torch.randn(128, 128, dtype=torch.bfloat16)} for _ in range(3)]
    quantizer = "quantize_nvfp4" if algorithm == "NVFP4" else "quantize_fp8_blockwise"
    with patch.object(
        weight_loader, quantizer, wraps=getattr(weight_loader, quantizer)
    ) as quantize:
        pipeline.load_transformer_quant_weights(weights)
        assert quantize.call_count == (2 if algorithm == "NVFP4" else 3)
    models = list(pipeline.transformer_quant_models())
    assert len(models) == 2
    source, target = models[0][1], models[1][1]
    assert source.mlp.down_proj.all_reduce is not target.mlp.down_proj.all_reduce
    assert (
        source.mlp.down_proj.all_reduce.routing_workspace
        is not target.mlp.down_proj.all_reduce.routing_workspace
    )
    for name in ("gate_up_proj", "down_proj"):
        left, right = getattr(source.mlp, name), getattr(target.mlp, name)
        assert left is not right and left.quant_method is not right.quant_method
        assert left._weights_transformed and right._weights_transformed
        assert left.weight.data_ptr() != right.weight.data_ptr()
        assert right.weight.dtype == torch.bfloat16
        for tensor_name, metadata in right.rebuild_tensor_metadata.items():
            assert metadata["param"] is getattr(right, tensor_name)
    assert source.mlp._can_fuse_gate_up_swiglu() == (algorithm == "NVFP4")
    assert source.mlp._can_fuse_swiglu_fp8_quant() == (algorithm == "FP8_BLOCK_SCALES")
    inputs = torch.randn(128, 128, dtype=torch.bfloat16, device="cuda")
    dispatcher = pipeline._transformer_quant_dispatchers["transformer"]
    with torch.inference_mode(), observe_quantization_paths(dispatcher) as trace:
        for step in range(4):
            trace.step = step
            pipeline._publish_denoise_step((step, 4))
            pipeline.transformer.mlp(inputs)
    assert_quantization_routes(
        trace,
        {
            (step, f"mlp.{projection}", "linear"): "bf16" if step in (0, 1) else "quantized"
            for step in range(4)
            for projection in ("gate_up_proj", "down_proj")
        },
    )
    if algorithm == "FP8_BLOCK_SCALES":
        down_calls = [
            event
            for event in trace.events
            if event["module"] == "mlp.down_proj" and event["step"] in (2, 3)
        ]
        assert len(down_calls) == 2
        assert all("torch.float8_e4m3fn" in event["input_dtypes"] for event in down_calls)
    else:
        fused_calls = [
            event for event in trace.events if event["entry_point"] == "_fused_gate_up_swiglu"
        ]
        assert {event["step"] for event in fused_calls} == {2, 3}
    pipeline._publish_denoise_step(None)
    expected = source.mlp.gate_up_proj.weight.detach().view(torch.uint8).cpu().clone()
    manager = ModuleOffloadManager(
        {"transformer": nn.ModuleList([source, target])}, device="cuda", pin_memory=False
    )
    manager.initialize()
    for _ in range(2):
        manager.stage("transformer")
        left, right = source.mlp.gate_up_proj.weight, target.mlp.gate_up_proj.weight
        assert left.data_ptr() != right.data_ptr()
        assert torch.equal(left.detach().view(torch.uint8).cpu(), expected)
        for model in (source, target):
            for projection in (model.mlp.gate_up_proj, model.mlp.down_proj):
                for name, metadata in projection.rebuild_tensor_metadata.items():
                    assert metadata["param"] is getattr(projection, name)
        manager._rebind_to_cpu("transformer")
        manager.active_stage_name = None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("execution_mode", ["compile", "cuda_graph"])
def test_execution_mode_preserves_quantization_routes(execution_mode):
    from torch._dynamo.testing import CompileCounterWithBackend

    from tensorrt_llm._utils import get_sm_version

    if get_sm_version() not in (100, 103):
        pytest.skip("Representative NVFP4 kernels require SM100/SM103")
    with torch.device("cuda"):
        pipeline = make_toy_quant_pipeline(
            block_count=1,
            linear_quant_ignore_steps=(0, 1),
            attention_quant_ignore_steps=(0, 2),
            real_kernels=True,
        )
    inputs = torch.randn(1, 128, 128, dtype=torch.bfloat16, device="cuda")
    runners = []
    try:
        with (
            torch.inference_mode(),
            observe_quantization_paths(
                pipeline._transformer_quant_dispatchers["transformer"], device_only=True
            ) as trace,
        ):
            counter = CompileCounterWithBackend("inductor")
            execute = {}
            for _, model in pipeline.transformer_quant_models():
                if execution_mode == "compile":
                    execute[id(model)] = torch.compile(model, backend=counter)
                else:
                    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
                    runners.append(runner)
                    model.register_cuda_graph_extra_key_fns(runner)
                    execute[id(model)] = runner.wrap(model)
            for _ in range(4):
                for step in range(4):
                    pipeline._publish_denoise_step((step, 4))
                    model = pipeline.transformer
                    execute[id(model)](inputs)
            for step in (0, 1, 2, 3, 0):
                pipeline._publish_denoise_step((step, 4))
                model = pipeline.transformer
                trace.reset()
                execute[id(model)](inputs)
                counts = trace.device_counts.cpu().tolist()
                for offset, ignored in ((0, step in (0, 1)), (2, step in (0, 2))):
                    assert counts[offset + int(not ignored)] > 0, counts
                    assert counts[offset + int(ignored)] == 0, counts
            if execution_mode == "compile":
                assert counter.frame_count > 0
            else:
                assert all(len(runner.graphs) == 2 for runner in runners)
    finally:
        for runner in runners:
            runner.clear()
        torch._dynamo.reset()
