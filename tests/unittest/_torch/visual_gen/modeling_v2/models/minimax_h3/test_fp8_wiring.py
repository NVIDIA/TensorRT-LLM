# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stub-only CPU control-flow probes.

Each test executes functions extracted from the family source by AST against stub namespaces.
These probes do not validate package imports, real operator contracts, numerical results or
GPU execution."""

import ast
import builtins
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.cpu_only

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tensorrt_llm").is_dir())
FAMILY = ROOT / "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3"


def _functions(path, names, namespace):
    tree = ast.parse((FAMILY / path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(FAMILY / path), "exec"), namespace)
    return namespace


class Declined(Exception):
    pass


def _admission(size=1, capability=(10, 7), excluded=()):
    quant = NS(quant_algo="FP8", is_module_excluded_from_quantization=lambda n: n in excluded)
    config = NS(
        model_configs={
            "transformer": NS(
                quant_config=quant,
                dynamic_weight_quant=False,
                force_dynamic_quantization=False,
                torch_dtype="bf16",
                pretrained_config=NS(
                    num_attention_heads=56, attention_head_dim=128, hidden_size=5376, num_layers=50
                ),
            )
        },
        quant_config=quant,
        dynamic_weight_quant=False,
        force_dynamic_quantization=False,
        attention=NS(
            backend="CUDNN",
            sparse_attention_config=None,
            quant_attention_config=NS(qk_dtype="fp8", v_dtype="fp8"),
        ),
        mapping=NS(tp_size=1),
        parallel=NS(async_ulysses=False, parallel_vae_size=1),
        visual_gen_mapping=NS(ulysses_size=size, world_size=size, cp_size=1),
        cuda_graph=NS(enable=False),
        torch_compile=NS(enable=True, enable_fullgraph=False),
        cpu_offload_config=NS(enable=False),
        runtime_lora=None,
        cache=None,
    )
    cuda = NS(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_capability=lambda: capability,
        get_device_properties=lambda _: NS(
            major=capability[0], minor=capability[1], multi_processor_count=212
        ),
    )
    ns = _functions(
        "fp8_scenarios.py",
        ("_check_common", "check_fp8_sm_107_u1", "check_fp8_sm_103_107_u4"),
        {
            "torch": NS(cuda=cuda, bfloat16="bf16"),
            "QuantAlgo": NS(FP8="FP8"),
            "NoScenario": Declined,
            "GATE_UP_AVAILABLE": True,
            "PROJECTION_AVAILABLE": True,
        },
    )
    return config, ns["check_fp8_sm_107_u1" if size == 1 else "check_fp8_sm_103_107_u4"]


@pytest.mark.parametrize("size,capability", [(1, (10, 7)), (4, (10, 3)), (4, (10, 7))])
def test_admits_static_fp8(size, capability):
    config, check = _admission(size, capability)
    check(config)


@pytest.mark.parametrize("size", [1, 4])
@pytest.mark.parametrize(
    "field,value",
    [
        ("dynamic_weight_quant", True),
        ("force_dynamic_quantization", True),
        ("runtime_lora", object()),
        ("cache", object()),
    ],
)
def test_rejects_mutable_or_dynamic_inputs(size, field, value):
    config, check = _admission(size)
    setattr(config, field, value)
    if field == "dynamic_weight_quant":
        config.model_configs["transformer"].dynamic_weight_quant = None
    with pytest.raises(Declined):
        check(config)


@pytest.mark.parametrize("size", [1, 4])
@pytest.mark.parametrize(
    "section,field,value",
    [
        ("mapping", "tp_size", 2),
        ("parallel", "async_ulysses", True),
        ("parallel", "ring_size", 2),
        ("visual_gen_mapping", "cp_size", 2),
        ("visual_gen_mapping", "world_size", 8),
        ("attention", "sparse_attention_config", object()),
        ("attention", "backend", "CUTEDSL"),
        ("cuda_graph", "enable", True),
        ("torch_compile", "enable_fullgraph", True),
        ("cpu_offload_config", "enable", True),
    ],
)
def test_rejects_incompatible_execution(size, section, field, value):
    config, check = _admission(size)
    setattr(getattr(config, section), field, value)
    with pytest.raises(Declined):
        check(config)


@pytest.mark.parametrize("size", [1, 4])
def test_sm100_keeps_family_path(size):
    config, check = _admission(size, (10, 0))
    with pytest.raises(Declined):
        check(config)


@pytest.mark.parametrize("size", [1, 4])
def test_rejects_step_dependent_linear_quantization(size):
    config, check = _admission(size)
    config.quant_config.ignore_steps = [0]
    with pytest.raises(Declined):
        check(config)


def test_u1_declines_without_rubin_helpers():
    config, check = _admission()
    check.__globals__["GATE_UP_AVAILABLE"] = False
    with pytest.raises(Declined, match="Rubin"):
        check(config)


@pytest.mark.parametrize("kernel", ["fp8_u1_gate_up_swiglu", "fp8_u1_projection_residual"])
@pytest.mark.parametrize("missing", ["cutlass", "rubin_helpers"])
def test_full_kernel_module_import_without_optional_helpers(kernel, missing):
    """Execute the entire module, including its imports, decorators and top-level dtype tables."""
    attempted = []
    cutlass = NS(cute=NS(), pipeline=NS(), utils=NS())
    cuda = NS(bindings=NS(driver=NS()))

    def import_optional(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "tensorrt_llm._torch.cute_dsl_utils":
            return NS(IS_CUTLASS_DSL_RUBIN_AVAILABLE=missing != "cutlass")
        if name == "torch":
            return NS()
        if name.startswith(("cutlass", "cuda")):
            attempted.append(name)
            if missing == "cutlass" or name == "cutlass.utils.rubin_helpers":
                raise ImportError(f"test intentionally hides {name}")
            return cuda if name.startswith("cuda") else cutlass
        return builtins.__import__(name, globals, locals, fromlist, level)

    namespace = {"__builtins__": {**vars(builtins), "__import__": import_optional}}
    source = FAMILY / "kernels" / f"{kernel}.py"
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    assert namespace["AVAILABLE"] is False
    if missing == "cutlass":
        assert attempted == []
    else:
        assert attempted[-1] == "cutlass.utils.rubin_helpers"
    if kernel == "fp8_u1_gate_up_swiglu":
        with pytest.raises(RuntimeError, match="unavailable"):
            namespace["_get_compiled"](0)
    else:
        assert namespace["block_shared_memory_bytes"](0) == 0
        assert namespace["supports"](None, None, None, None, None, None) is False
        with pytest.raises(RuntimeError, match="unavailable"):
            namespace["compile_kernel"](0, 5376, 7168, 2, None, None)


def test_u1_exclusions_follow_fused_checkpoint_names():
    whole = tuple(
        "transformer_blocks.0." + n
        for n in (
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "ff.net.0.proj",
            "ff.net.2",
        )
    )
    config, check = _admission(excluded=whole)
    check(config)
    for excluded in (whole[:1], whole[:3], whole[3:]):
        config, check = _admission(excluded=excluded)
        with pytest.raises(Declined):
            check(config)


@pytest.mark.parametrize("size,tiling", [(None, False), (1, False), (4, False), (4, True)])
def test_vae_conversion_and_fp16_fusions_are_exclusive(size, tiling):
    calls = []
    linear = NS(to=lambda dtype: calls.append(("cast", dtype)))
    decoder = NS(modules=lambda: [linear], parameters=lambda: iter([NS(device="cuda")]))
    vae = NS(
        decoder=decoder,
        calibrate_tile_decode_memory=lambda: calls.append("calibrate"),
        enable_tiling=lambda **kw: calls.append("tiling"),
    )
    ns = _functions(
        "components/vae.py",
        ("_prepare_vae_decoder",),
        {
            "TiledAutoencoderKLMiniMaxH3": object,
            "torch": NS(nn=NS(Linear=NS), float16="fp16"),
            "install_fused_vae_norms": lambda *a, **k: calls.append("norms"),
            "install_fused_vae_ffn": lambda *a, **k: calls.append("ffn"),
            "configure_u4_video_vae_pre_load": lambda *a: calls.append("pre"),
            "configure_u4_video_vae_post_load": lambda *a, **k: calls.append(("fp8", k)) or True,
        },
    )
    ns["_prepare_vae_decoder"](vae, fp8_ulysses_size=size, fp8_tiling=tiling)
    assert calls[0] == ("cast", "fp16") and calls[-1] == "calibrate"
    if size is None:
        assert calls == [("cast", "fp16"), "norms", "ffn", "calibrate"]
    else:
        assert "norms" not in calls and "ffn" not in calls
        assert calls[1:3] == ["pre", ("fp8", {"ulysses_size": size})]
        assert ("tiling" in calls) == (size == 1 or tiling)


def test_cleanup_releases_workspace_and_allows_reinitialization():
    calls = []
    attention = NS(_fp8_workspace=NS(cleanup=lambda: calls.append("cleanup")))
    transformer = NS(transformer_blocks=[NS(attn=attention)], _fp8_initialized=True)
    ns = _functions("components/fp8_scenario.py", ("cleanup_fp8_transformer",), {})
    ns["cleanup_fp8_transformer"](transformer)
    assert calls == ["cleanup"]
    assert attention._fp8_workspace is None
    assert not transformer._fp8_initialized
    ns["cleanup_fp8_transformer"](transformer)
    assert calls == ["cleanup"]


@pytest.mark.parametrize("size,managed", [(1, False), (4, False), (4, True)])
def test_nvfp4_post_load_routes_to_fp8_vae(size, managed):
    calls = []
    tree = ast.parse((FAMILY / "pipeline.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "H3PipelineBase")
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "post_load_weights"
    )
    ns = {
        "super": lambda: NS(post_load_weights=lambda: None),
        "FP8_SCENARIOS": ("fp8_sm107_u1", "fp8_sm103_107_u4"),
        "ulysses_size": lambda config: config.size,
        "_prepare_vae_decoder": lambda vae, **kw: calls.append(kw),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), "pipeline.py", "exec"), ns)
    pipeline = NS(
        _h3_scenario="nvfp4_sm107_u1_u4",
        transformer=NS(initialize_nvfp4_scenario=lambda: None),
        _iter_attention_runtimes=lambda: (),
        _configure_scheduler_shifts=lambda: None,
        pipeline_config=NS(size=size),
        device=NS(type="cuda"),
        vae=object(),
        audio_vae=None,
        offloader=NS(requested_components=lambda: {"vae"} if managed else set()),
    )
    if managed:
        with pytest.raises(ValueError, match="resident VAE"):
            ns["post_load_weights"](pipeline)
        assert calls == []
    else:
        ns["post_load_weights"](pipeline)
        assert calls == [{"fp8_ulysses_size": size, "fp8_tiling": True}]


@pytest.mark.parametrize("fused", [False, True])
def test_block_consumes_precomputed_conditioning(fused):
    calls = []

    class Tensor:
        shape = (1, 5, 5376)
        ndim = 3
        dtype = "bf16"

        def to(self, *args):
            return self

        def contiguous(self):
            return self

        def reshape(self, *args):
            return self

    tensor = Tensor()
    modulation = object()
    linear = NS(weight=tensor, input_scale=tensor, weight_scale=tensor)
    block = NS(
        _fp8_fused=fused,
        norm1=NS(weight=tensor, variance_epsilon=1e-6),
        norm2=NS(weight=tensor, variance_epsilon=1e-6),
        _fp8_qkv_reciprocal=tensor,
        _fp8_gate_up_reciprocal=tensor,
        _fp8_output_quant_factor=tensor,
        _fp8_packed_gate_up=tensor,
        attn=NS(to_out=[linear if fused else lambda x: x]),
        ff=NS(gate_up_proj=linear, down_proj=linear),
    )

    def norm(*args):
        assert args[2] is modulation
        calls.append("norm")
        return tensor

    ns = _functions(
        "components/fp8_scenario.py",
        ("forward_fp8_block",),
        {
            "torch": NS(bfloat16="bf16", int64="i64"),
            "ops": NS(
                norm=norm,
                attention_projection=lambda *a: (tensor, tensor),
                gate_up=lambda *a: tensor,
                down=lambda *a: "fused-result",
            ),
            "_attention": lambda *a: tensor,
            "h3_norm_mod": norm,
            "h3_gate_res_norm_mod": lambda *a: (tensor, tensor),
            "Fp8UlyssesMlpMixin": NS(_forward_mlp_residual=lambda *a: "stock-result"),
        },
    )
    result = ns["forward_fp8_block"](
        block, tensor, None, tensor, None, None, None, None, precomputed_mod=modulation
    )
    assert result == ("fused-result" if fused else "stock-result")
    assert calls == ["norm"]


@pytest.mark.parametrize("scenario", [None, "fp8_sm103_107_u4", "nvfp4_sm107_u1_u4"])
def test_h3_pipeline_ulysses_padding_guard_admits_selected_cudnn_scenario(scenario):
    """Stub-only: MiniMaxH3Pipeline.__init__ admits CUDNN Ulysses when select_scenario matches."""
    tree = ast.parse((FAMILY / "h3_pipeline/pipeline.py").read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniMaxH3Pipeline"
    )
    init_fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    super_calls = []
    ns = {
        "DiffusionPipelineConfig": object,
        "PADDED_ATTENTION": "VANILLA",
        "takes_key_padding_mask": lambda attn: attn.backend != "CUDNN",
        "select_scenario": lambda cfg: scenario,
        "super": lambda: NS(__init__=lambda cfg: super_calls.append(cfg)),
    }
    exec(
        compile(ast.Module(body=[init_fn], type_ignores=[]), "h3_pipeline/pipeline.py", "exec"), ns
    )
    cfg = NS(
        parallel=NS(text_encoder_tp_size=1),
        visual_gen_mapping=NS(
            world_size=4,
            cfg_size=1,
            cp_size=1,
            ring_size=1,
            attn2d_row_size=1,
            attn2d_col_size=1,
            ulysses_size=4,
        ),
        mapping=NS(world_size=4, tp_size=1),
        attention=NS(backend="CUDNN"),
        extra_attrs={},
    )
    self_stub = NS(_setup_text_encoder_group=lambda ws: None)
    if scenario is not None:
        ns["__init__"](self_stub, cfg)
        assert super_calls == [cfg]
    else:
        with pytest.raises(NotImplementedError, match="VANILLA"):
            ns["__init__"](self_stub, cfg)
        assert super_calls == []


@pytest.mark.parametrize("scenario", [None, "fp8_sm103_107_u4", "nvfp4_sm107_u1_u4"])
def test_registered_pipeline_passes_admission_to_transformer_constructor(scenario):
    """Stub-only: geometry selection reaches the constructor before weight loading."""
    tree = ast.parse((FAMILY / "h3_pipeline/pipeline.py").read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniMaxH3Pipeline"
    )
    init_fn = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_init_transformer"
    )
    config = object()
    calls = []
    ns = {
        "MiniMaxH3Transformer3DModel": lambda cfg, **kw: calls.append((cfg, kw)),
        "trunk_attention_for": lambda cfg: "attention-class",
    }
    exec(compile(ast.Module(body=[init_fn], type_ignores=[]), "pipeline.py", "exec"), ns)
    ns["_init_transformer"](
        NS(
            pipeline_config=NS(primary_model_config=config),
            attention_runtime="runtime",
            _h3_scenario=scenario,
        )
    )
    assert calls == [
        (
            config,
            {
                "attention_cls": "attention-class",
                "attention_runtime": "runtime",
                "scenario": scenario,
            },
        )
    ]
