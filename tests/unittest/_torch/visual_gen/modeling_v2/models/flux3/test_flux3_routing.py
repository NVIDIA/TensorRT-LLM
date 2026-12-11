# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the FLUX.3 V1/V2 router (``modeling_v2/models/flux3/routing.py``).

For each target (sm_120, sm_107): the claim, each decline, the ``ImportError`` fallback, V1
when the opt-in is unset, the ``require`` errors, the V2-only attention recipe and the registry
hook. Klein Base (``route_base``): the sm_107 target's Klein Base mode claims it under the same
opt-in, V1's ``Flux3Pipeline`` serves it otherwise, sm_120 declines it, and each router declines
the other's checkpoint. The device and the target import are injected, so nothing here needs a
GPU or the targets' native ops.
"""

import json
import pathlib
import sys
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3 import routing

pytestmark = pytest.mark.cpu_only

KLEIN = "/home/scratch.trt_llm_data_ci/llm-models/flux-3-image-klein"
KLEIN_BASE = "/home/scratch.trt_llm_data_ci/llm-models/flux-3-image-klein-base"


class _Target:
    pass


class _V1:
    pass


def _bfl_config() -> dict:
    return {
        "format_version": 1,
        "model": "flux-3-image-klein",
        "quantization": "nvfp4",
        "dit": {
            "hidden": 3072,
            "heads": 24,
            "depth": 5,
            "depth_single": 28,
            "mlp_ratio": 3.0,
            "axes_dim": [32, 32, 32, 32],
            "theta": 10000,
            "in_channels": {"image": 128, "image_cond": 128, "text": 20480},
            "out_modes": ["image"],
            "image_rope_scale": 0.5,
            "flow_map": True,
        },
    }


def _excludes(bf16_blocks) -> list:
    return sorted(f"{block}.{p}" for block in bf16_blocks for p in routing._PROJECTIONS) + [
        "emb_in.image",
        "final_layer.image.linear",
    ]


def _write_checkpoint(root, bfl=None, quant_algo="NVFP4", bf16_blocks=routing._BF16_BLOCKS):
    directory = root / "variants" / "nvfp4"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(bfl or _bfl_config()))
    (directory / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "quantization": {
                    "quant_algo": quant_algo,
                    "group_size": 16,
                    "exclude_modules": _excludes(bf16_blocks),
                }
            }
        )
    )
    return str(root)


def _config(**overrides) -> SimpleNamespace:
    quant = SimpleNamespace(
        qk_dtype="fp8",
        v_dtype="fp8",
        q_block_size=0,
        k_block_size=0,
        v_block_size=0,
        smooth_k=False,
        smooth_v=False,
        vc_attention=False,
    )
    config = SimpleNamespace(
        extra_attrs={"variant": "nvfp4"},
        dynamic_weight_quant=False,
        force_dynamic_quantization=False,
        attention=SimpleNamespace(
            backend="FLASHINFER", quant_attention_config=quant, sparse_attention_config=None
        ),
        torch_compile=SimpleNamespace(enable=True, enable_fullgraph=False),
        parallel=SimpleNamespace(
            cfg_size=1,
            ulysses_size=1,
            ring_size=1,
            attn2d_size=(1, 1),
            tp_size=1,
            parallel_vae_size=1,
            text_encoder_tp_size=1,
        ),
        runtime_lora=None,
        cache=None,
        cpu_offload_config=SimpleNamespace(enable=False),
        vae_conv_quant_config=None,
    )
    for path, value in overrides.items():
        target = config
        *parents, leaf = path.split(".")
        for name in parents:
            target = getattr(target, name)
        setattr(target, leaf, value)
    return config


def _config_sm107(**overrides) -> SimpleNamespace:
    """The sm_107 target's deployment: V1's default attention (VANILLA, unquantized)."""
    return _config(**{**_V1_DEFAULT_ATTENTION, **overrides})


@pytest.fixture
def checkpoint(tmp_path):
    return _write_checkpoint(tmp_path)


@pytest.fixture
def v1(monkeypatch):
    monkeypatch.setattr(routing, "_v1_pipeline", lambda config: _V1)


def _route(config, checkpoint_dir, capability=(12, 0)):
    return routing.route(
        config, checkpoint_dir, capability=capability, import_target=lambda: _Target
    )


@pytest.mark.parametrize("value", ["1", "auto", "require", "AUTO"])
def test_claims_the_klein_nvfp4_sm120_deployment(monkeypatch, checkpoint, v1, value) -> None:
    monkeypatch.setenv(routing.ENV_VAR, value)
    assert _route(_config(), checkpoint) is _Target


@pytest.mark.parametrize("value", [None, "", "0", "off"])
def test_v1_when_the_opt_in_is_unset(monkeypatch, checkpoint, v1, value) -> None:
    if value is None:
        monkeypatch.delenv(routing.ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(routing.ENV_VAR, value)

    def no_import():
        raise AssertionError("the target must not be imported when V2 is off")

    assert routing.route(_config(), checkpoint, capability=(12, 0), import_target=no_import) is _V1


@pytest.mark.parametrize("capability", sorted(routing.TARGETS), ids=lambda c: f"sm{c[0]}{c[1]}")
def test_off_imports_no_target_module(monkeypatch, capability) -> None:
    """Unset: the real V1 class, and no target (nor the catalog) is imported."""
    monkeypatch.delenv(routing.ENV_VAR, raising=False)
    packages = tuple(target.module.rsplit(".", 1)[0] for target in routing.TARGETS.values())
    for name in list(sys.modules):
        if name.startswith(packages):
            monkeypatch.delitem(sys.modules, name)
    from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import Flux3DistilledPipeline

    cls = routing.route(_config(), "/nonexistent", capability=capability)
    assert cls is Flux3DistilledPipeline.resolve_variant(_config())
    assert not [name for name in sys.modules if name.startswith(packages)]


def test_bad_opt_in_value_raises(monkeypatch, checkpoint, v1) -> None:
    monkeypatch.setenv(routing.ENV_VAR, "yes")
    with pytest.raises(ValueError, match="expected one of"):
        _route(_config(), checkpoint)


_NON_FP8_ATTENTION = {
    "attention.backend": "TRTLLM",
    "attention.quant_attention_config": None,
}
_V1_DEFAULT_ATTENTION = {
    "attention.backend": "VANILLA",
    "attention.quant_attention_config": None,
}

#: (id, config overrides, checkpoint kwargs, capability, reason fragment) of each decline.
#: Every engine decline also changes the attention recipe away from the V2-only one, so that
#: auto falls back to V1 (with the V2-only recipe it raises instead: see below).
_DECLINES = [
    ("sm100", {}, {}, (10, 0), "compute capability"),
    ("no-gpu", {}, {}, None, "compute capability"),
    ("variant-none", {"extra_attrs": {"variant": None}}, {}, (12, 0), "variant"),
    ("variant-fp8r", {"extra_attrs": {"variant": "fp8r"}}, {}, (12, 0), "variant"),
    (
        "other-shape",
        {},
        {"bfl": {**_bfl_config(), "dit": {**_bfl_config()["dit"], "depth": 4}}},
        (12, 0),
        "DiT shape",
    ),  # fmt: skip
    ("not-nvfp4", {}, {"quant_algo": "FP8"}, (12, 0), "static NVFP4"),
    (
        "split-block",
        {},
        {"bf16_blocks": routing._BF16_BLOCKS - {"single_blocks.27"}},
        (12, 0),
        "keeps blocks",
    ),  # fmt: skip
    ("dynamic-quant", {"dynamic_weight_quant": True}, {}, (12, 0), "dynamic weight"),
    ("attention", _NON_FP8_ATTENTION, {}, (12, 0), "attention"),
    (
        "block-sizes",
        {"attention.quant_attention_config.q_block_size": 1},
        {},
        (12, 0),
        "attention",
    ),  # fmt: skip
    ("no-compile", {"torch_compile.enable": False}, {}, (12, 0), "torch_compile"),
    ("fullgraph", {"torch_compile.enable_fullgraph": True}, {}, (12, 0), "torch_compile"),
    ("ulysses", {"parallel.ulysses_size": 2}, {}, (12, 0), "parallel sizes"),
    ("tp", {"parallel.tp_size": 2}, {}, (12, 0), "parallel sizes"),
    ("cfg", {"parallel.cfg_size": 2}, {}, (12, 0), "parallel sizes"),
    ("lora", {"runtime_lora": object()}, {}, (12, 0), "runtime_lora"),
    ("cache", {"cache": object()}, {}, (12, 0), "cache_config"),
    ("offload", {"cpu_offload_config.enable": True}, {}, (12, 0), "cpu_offload"),
    ("nvfp4-vae", {"vae_conv_quant_config": object()}, {}, (12, 0), "NVFP4 VAE"),
]


@pytest.mark.parametrize(
    "overrides,ckpt,capability,why", [d[1:] for d in _DECLINES], ids=[d[0] for d in _DECLINES]
)
def test_each_decline(monkeypatch, tmp_path, v1, overrides, ckpt, capability, why) -> None:
    _check_decline(monkeypatch, tmp_path, _config(**overrides), ckpt, capability, why)


def _check_decline(monkeypatch, tmp_path, config, ckpt, capability, why) -> None:
    root = _write_checkpoint(tmp_path, **ckpt)
    with pytest.raises(routing.NoTarget, match=why):
        routing.claim(config, root, capability, import_target=lambda: _Target)
    if capability is None:
        return  # route() would query this machine's GPU instead
    # auto: V1 when the recipe is one V1 runs; require: an error naming the reason.
    monkeypatch.setenv(routing.ENV_VAR, "require")
    with pytest.raises(ValueError, match=why):
        _route(config, root, capability)
    monkeypatch.setenv(routing.ENV_VAR, "auto")
    if routing.attention_recipe(config) == routing.V2_ONLY_ATTENTION:
        with pytest.raises(ValueError, match="runs only on the FLUX.3 V2 target"):
            _route(config, root, capability)
    else:
        assert _route(config, root, capability) is _V1


def test_auto_with_the_v2_only_recipe_never_builds_v1(monkeypatch, checkpoint, v1) -> None:
    """FLASHINFER per-tensor FP8 Q/K/V on a declined deployment raises instead of
    building a V1 pipeline that cannot run that recipe."""
    monkeypatch.setenv(routing.ENV_VAR, "auto")
    config = _config(**{"parallel.ulysses_size": 2})
    with pytest.raises(ValueError, match="runs only on the FLUX.3 V2 target.*parallel sizes"):
        _route(config, checkpoint)


def test_missing_variant_files_decline(monkeypatch, tmp_path, v1) -> None:
    monkeypatch.setenv(routing.ENV_VAR, "require")
    with pytest.raises(ValueError, match="not found"):
        _route(_config(), str(tmp_path))


def test_import_error_falls_back_under_auto(monkeypatch, checkpoint, v1) -> None:
    """Claim checks first, the target import last; its ImportError declines."""
    calls = []

    def broken():
        calls.append(1)
        raise ImportError("libth_common has no vg_catalog ops")

    config = _config(**_NON_FP8_ATTENTION)
    with pytest.raises(routing.NoTarget):
        routing.claim(config, checkpoint, (12, 0), import_target=broken)
    assert not calls, "a declined deployment must not import the target"

    config = _config()
    monkeypatch.setenv(routing.ENV_VAR, "auto")
    # The V2-only recipe cannot fall back, so use the import failure with require and auto:
    with pytest.raises(ValueError, match="runs only on the FLUX.3 V2 target.*cannot be imported"):
        routing.route(config, checkpoint, capability=(12, 0), import_target=broken)
    monkeypatch.setenv(routing.ENV_VAR, "require")
    with pytest.raises(ValueError, match="cannot be imported"):
        routing.route(config, checkpoint, capability=(12, 0), import_target=broken)
    assert len(calls) == 2


def test_import_error_with_a_v1_recipe_falls_back(monkeypatch, checkpoint, v1) -> None:
    """auto + ImportError + a recipe V1 runs (the claim's attention check is bypassed here by
    accepting any recipe) -> V1."""
    monkeypatch.setattr(routing, "_check_engine", lambda engine, target: None)
    monkeypatch.setenv(routing.ENV_VAR, "auto")

    def broken():
        raise ImportError("no target")

    config = _config(**_NON_FP8_ATTENTION)
    assert routing.route(config, checkpoint, capability=(12, 0), import_target=broken) is _V1


# ---------------------------------------------------------------------------------------------
# The sm_107 target: V1's default attention on SM107.
# ---------------------------------------------------------------------------------------------


def test_targets_by_capability() -> None:
    """One target per GPU, each in its own directory of this family."""
    assert sorted(routing.TARGETS) == [(10, 7), (12, 0)]
    family = pathlib.Path(routing.__file__).parent
    for (major, minor), target in routing.TARGETS.items():
        package, module = target.module.rsplit(".", 1)
        directory = package.rsplit(".", 1)[1]
        assert directory == f"flux3_klein_nvfp4__sm_{major}{minor}__tp1"
        assert (family / directory / f"{module}.py").is_file()
        assert target.cls == f"Flux3KleinNvfp4Sm{major}{minor}Tp1Pipeline"
    assert routing.TARGETS[(12, 0)].attention == routing.V2_ONLY_ATTENTION
    assert routing.TARGETS[(10, 7)].attention == routing.V1_DEFAULT_ATTENTION


@pytest.mark.parametrize("value", ["1", "auto", "require", "AUTO"])
def test_claims_the_klein_nvfp4_sm107_deployment(monkeypatch, checkpoint, v1, value) -> None:
    monkeypatch.setenv(routing.ENV_VAR, value)
    assert _route(_config_sm107(), checkpoint, (10, 7)) is _Target


def test_sm107_claims_the_v1_example_config(monkeypatch, checkpoint, v1) -> None:
    """``examples/visual_gen/configs/flux3-fp4-1gpu.yaml`` (V1's 1-GPU NVFP4 config) parses to
    the recipe and compile settings the sm_107 target claims."""
    from tensorrt_llm.visual_gen.args import VisualGenArgs

    root = pathlib.Path(__file__).resolve().parents[7]
    args = VisualGenArgs.from_yaml(root / "examples/visual_gen/configs/flux3-fp4-1gpu.yaml")
    assert routing.attention_recipe(args) == routing.V1_DEFAULT_ATTENTION
    compile_config = args.torch_compile_config
    assert (compile_config.enable, compile_config.enable_fullgraph) == (True, False)
    config = _config_sm107(
        **{
            "torch_compile.enable": compile_config.enable,
            "torch_compile.enable_fullgraph": compile_config.enable_fullgraph,
        }
    )
    monkeypatch.setenv(routing.ENV_VAR, "require")
    assert _route(config, checkpoint, (10, 7)) is _Target


#: (id, config overrides on the sm_107 deployment, checkpoint kwargs, capability, reason) of
#: each sm_107 decline; every one falls back to V1 under auto except the V2-only recipe.
_SM107_DECLINES = [
    ("sm100", {}, {}, (10, 0), "compute capability"),
    ("sm103", {}, {}, (10, 3), "compute capability"),
    ("sm90", {}, {}, (9, 0), "compute capability"),
    ("variant-none", {"extra_attrs": {"variant": None}}, {}, (10, 7), "variant"),
    ("not-nvfp4", {}, {"quant_algo": "FP8"}, (10, 7), "static NVFP4"),
    (
        "split-block",
        {},
        {"bf16_blocks": routing._BF16_BLOCKS - {"single_blocks.27"}},
        (10, 7),
        "keeps blocks",
    ),  # fmt: skip
    ("dynamic-quant", {"dynamic_weight_quant": True}, {}, (10, 7), "dynamic weight"),
    ("trtllm-attention", {"attention.backend": "TRTLLM"}, {}, (10, 7), "VANILLA"),
    (
        "v2-only-attention",
        {
            "attention.backend": "FLASHINFER",
            "attention.quant_attention_config": _config().attention.quant_attention_config,
        },
        {},
        (10, 7),
        "VANILLA",
    ),  # fmt: skip
    (
        "sparse",
        {"attention.sparse_attention_config": SimpleNamespace(algorithm="sol_attn")},
        {},
        (10, 7),
        "VANILLA",
    ),  # fmt: skip
    ("no-compile", {"torch_compile.enable": False}, {}, (10, 7), "torch_compile"),
    ("fullgraph", {"torch_compile.enable_fullgraph": True}, {}, (10, 7), "torch_compile"),
    ("ulysses", {"parallel.ulysses_size": 2}, {}, (10, 7), "parallel sizes"),
    ("tp", {"parallel.tp_size": 2}, {}, (10, 7), "parallel sizes"),
    ("cfg", {"parallel.cfg_size": 2}, {}, (10, 7), "parallel sizes"),
    ("lora", {"runtime_lora": object()}, {}, (10, 7), "runtime_lora"),
    ("cache", {"cache": object()}, {}, (10, 7), "cache_config"),
    ("offload", {"cpu_offload_config.enable": True}, {}, (10, 7), "cpu_offload"),
    ("nvfp4-vae", {"vae_conv_quant_config": object()}, {}, (10, 7), "NVFP4 VAE"),
]


@pytest.mark.parametrize(
    "overrides,ckpt,capability,why",
    [d[1:] for d in _SM107_DECLINES],
    ids=[d[0] for d in _SM107_DECLINES],
)
def test_each_sm107_decline(monkeypatch, tmp_path, v1, overrides, ckpt, capability, why) -> None:
    _check_decline(monkeypatch, tmp_path, _config_sm107(**overrides), ckpt, capability, why)


def test_sm120_recipe_on_sm107_never_builds_v1(monkeypatch, checkpoint, v1) -> None:
    """The sm_120 target's FP8 attention recipe on an SM107 GPU: no target runs it there, and
    V1 cannot run it, so auto raises."""
    monkeypatch.setenv(routing.ENV_VAR, "auto")
    with pytest.raises(ValueError, match="runs only on the FLUX.3 V2 target.*VANILLA"):
        _route(_config(), checkpoint, (10, 7))


def test_sm107_import_error_falls_back_under_auto(monkeypatch, checkpoint, v1) -> None:
    """The target's ImportError declines; with V1's default recipe, auto falls back to V1 with
    a warning and require raises. Other declines fall back at info level."""

    def broken():
        raise ImportError("no Prims-TS NVFP4 QKV")

    warnings = []
    monkeypatch.setattr(routing.logger, "warning", warnings.append)
    config = _config_sm107()
    monkeypatch.setenv(routing.ENV_VAR, "auto")
    assert routing.route(config, checkpoint, capability=(10, 7), import_target=broken) is _V1
    assert len(warnings) == 1 and "cannot be imported" in warnings[0]
    assert _route(_config_sm107(**{"parallel.tp_size": 2}), checkpoint, (10, 7)) is _V1
    assert len(warnings) == 1
    monkeypatch.setenv(routing.ENV_VAR, "require")
    with pytest.raises(ValueError, match="cannot be imported"):
        routing.route(config, checkpoint, capability=(10, 7), import_target=broken)


def test_real_klein_checkpoint_layout_is_claimed(monkeypatch, v1) -> None:
    """The CI klein checkpoint's variants/nvfp4 files match the claim (skipped without it)."""
    import os

    if not os.path.isdir(f"{KLEIN}/variants/nvfp4"):
        pytest.skip("klein checkpoint not available")
    routing._check_identity(_config(), KLEIN)


def test_registry_routes_klein_through_the_router() -> None:
    from tensorrt_llm._torch.visual_gen.models.flux3 import pipeline_flux3  # noqa: F401
    from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY

    entry = PIPELINE_REGISTRY[routing.PIPELINE_CLASS_NAME]
    assert entry.router is not None
    # Klein Base has its own router (route_base), the PR's one V1 edit.
    assert PIPELINE_REGISTRY[routing.BASE_PIPELINE_CLASS_NAME].router is not None


@pytest.mark.parametrize(
    "opt_in,sm,accepted",
    [(None, 120, False), ("0", 120, False), ("auto", 120, True), ("require", 120, True),
     ("auto", 100, False), ("auto", 90, False)],
)  # fmt: skip
def test_args_offer_the_v2_only_recipe_only_with_the_opt_in_on_sm120(
    monkeypatch, opt_in, sm, accepted
) -> None:
    """VisualGenArgs accepts FLASHINFER (fp8, fp8, (0, 0, 0)) only with the
    opt-in on SM120 and rejects it otherwise (the router's claim decides the rest, see
    test_auto_with_the_v2_only_recipe_never_builds_v1)."""
    from tensorrt_llm.visual_gen import args as vg_args

    assert vg_args.FLUX3_MODELING_V2_ENV_VAR == routing.ENV_VAR
    monkeypatch.setattr(vg_args, "get_sm_version", lambda: sm)
    if opt_in is None:
        monkeypatch.delenv(routing.ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(routing.ENV_VAR, opt_in)
    recipe = {"qk_dtype": "fp8", "v_dtype": "fp8"}
    if accepted:
        vg_args.AttentionConfig(backend="FLASHINFER", quant_attention_config=recipe)
    else:
        with pytest.raises(ValueError, match="FLUX.3 Modeling V2"):
            vg_args.AttentionConfig(backend="FLASHINFER", quant_attention_config=recipe)
    # The PR's own FLASHINFER recipes are unaffected either way.
    vg_args.AttentionConfig(
        backend="FLASHINFER", quant_attention_config={"qk_dtype": "nvfp4", "v_dtype": "nvfp4"}
    )


# ---------------------------------------------------------------------------------------------
# Klein Base (Flux3ModularPipeline): route_base and the sm_107 target's Klein Base mode.
# ---------------------------------------------------------------------------------------------


class _V1Base:
    pass


def _bfl_config_base() -> dict:
    """Klein Base's variants/nvfp4/config.json: klein's DiT without the ``flow_map`` key."""
    config = _bfl_config()
    config["dit"] = {key: value for key, value in config["dit"].items() if key != "flow_map"}
    return config


@pytest.fixture
def base_checkpoint(tmp_path):
    return _write_checkpoint(tmp_path, bfl=_bfl_config_base())


@pytest.fixture
def v1_base(monkeypatch):
    monkeypatch.setattr(routing, "_v1_base_pipeline", lambda config: _V1Base)
    monkeypatch.setattr(routing, "_v1_pipeline", lambda config: _V1)


def _route_base(config, checkpoint_dir, capability=(10, 7)):
    return routing.route_base(
        config, checkpoint_dir, capability=capability, import_target=lambda: _Target
    )


def test_base_shape_is_klein_without_the_flow_map() -> None:
    assert routing._dit_shape(_bfl_config()) == routing._DIT_SHAPE
    assert routing._dit_shape(_bfl_config_base()) == routing._BASE_DIT_SHAPE
    differ = [
        i for i, (a, b) in enumerate(zip(routing._DIT_SHAPE, routing._BASE_DIT_SHAPE)) if a != b
    ]
    assert len(routing._BASE_DIT_SHAPE) == len(routing._DIT_SHAPE) and differ == [9]
    assert routing._DIT_SHAPE[9] is True and routing._BASE_DIT_SHAPE[9] is False


def test_base_classes_by_target() -> None:
    """Only the sm_107 target has a Klein Base mode, a class of its pipeline module."""
    import ast

    assert routing.TARGETS[(12, 0)].base_cls is None
    target = routing.TARGETS[(10, 7)]
    assert target.base_cls == "Flux3KleinBaseNvfp4Sm107Tp1Pipeline"
    family = pathlib.Path(routing.__file__).parent
    package, module = target.module.rsplit(".", 1)
    source = (family / package.rsplit(".", 1)[1] / f"{module}.py").read_text()
    classes = {node.name for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
    assert {target.cls, target.base_cls} <= classes


@pytest.mark.parametrize("value", ["1", "auto", "require", "AUTO"])
def test_sm107_claims_klein_base(monkeypatch, base_checkpoint, v1_base, value) -> None:
    monkeypatch.setenv(routing.ENV_VAR, value)
    assert _route_base(_config_sm107(), base_checkpoint) is _Target


def test_sm107_claim_imports_the_base_class(monkeypatch, tmp_path, base_checkpoint) -> None:
    """route_base imports the target's Klein Base class, route its klein class."""
    imported = []

    def fake_import(target, *, base=False):
        imported.append(target.base_cls if base else target.cls)
        return _Target

    monkeypatch.setattr(routing, "_import_target", fake_import)
    klein = _write_checkpoint(tmp_path / "klein")
    assert routing.claim(_config_sm107(), base_checkpoint, (10, 7), base=True) is _Target
    assert routing.claim(_config_sm107(), klein, (10, 7)) is _Target
    assert imported == ["Flux3KleinBaseNvfp4Sm107Tp1Pipeline", "Flux3KleinNvfp4Sm107Tp1Pipeline"]


@pytest.mark.parametrize("value", [None, "", "0", "off"])
def test_base_v1_when_the_opt_in_is_unset(monkeypatch, base_checkpoint, v1_base, value) -> None:
    if value is None:
        monkeypatch.delenv(routing.ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(routing.ENV_VAR, value)

    def no_import():
        raise AssertionError("the target must not be imported when V2 is off")

    cls = routing.route_base(
        _config_sm107(), base_checkpoint, capability=(10, 7), import_target=no_import
    )
    assert cls is _V1Base


@pytest.mark.parametrize("capability", sorted(routing.TARGETS), ids=lambda c: f"sm{c[0]}{c[1]}")
def test_base_off_imports_no_target_module(monkeypatch, capability) -> None:
    """Unset: V1's real Klein Base class, and no target is imported."""
    monkeypatch.delenv(routing.ENV_VAR, raising=False)
    packages = tuple(target.module.rsplit(".", 1)[0] for target in routing.TARGETS.values())
    for name in list(sys.modules):
        if name.startswith(packages):
            monkeypatch.delitem(sys.modules, name)
    from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import Flux3Pipeline

    cls = routing.route_base(_config(), "/nonexistent", capability=capability)
    assert cls is Flux3Pipeline.resolve_variant(_config())
    assert not [name for name in sys.modules if name.startswith(packages)]


def test_base_bad_opt_in_value_raises(monkeypatch, base_checkpoint, v1_base) -> None:
    monkeypatch.setenv(routing.ENV_VAR, "yes")
    with pytest.raises(ValueError, match="expected one of"):
        _route_base(_config_sm107(), base_checkpoint)


def _check_base_decline(monkeypatch, root, config, capability, why) -> None:
    with pytest.raises(routing.NoTarget, match=why):
        routing.claim(config, root, capability, import_target=lambda: _Target, base=True)
    if capability is None:
        return  # route_base() would query this machine's GPU instead
    monkeypatch.setenv(routing.ENV_VAR, "require")
    with pytest.raises(ValueError, match=why):
        _route_base(config, root, capability)
    monkeypatch.setenv(routing.ENV_VAR, "auto")
    if routing.attention_recipe(config) == routing.V2_ONLY_ATTENTION:
        with pytest.raises(ValueError, match="runs only on the FLUX.3 V2 target"):
            _route_base(config, root, capability)
    else:
        assert _route_base(config, root, capability) is _V1Base


@pytest.mark.parametrize(
    "overrides,ckpt,capability,why",
    [d[1:] for d in _SM107_DECLINES],
    ids=[d[0] for d in _SM107_DECLINES],
)
def test_each_sm107_base_decline(
    monkeypatch, tmp_path, v1_base, overrides, ckpt, capability, why
) -> None:
    """Klein Base on the sm_107 target declines what klein declines (CFG parallelism and step
    caching included, which V1 Klein Base runs), and falls back to V1's Flux3Pipeline."""
    root = _write_checkpoint(tmp_path, **{"bfl": _bfl_config_base(), **ckpt})
    _check_base_decline(monkeypatch, root, _config_sm107(**overrides), capability, why)


def test_sm120_declines_klein_base(monkeypatch, base_checkpoint, v1_base) -> None:
    """The sm_120 target has no Klein Base mode: auto keeps V1 Klein Base, require raises."""
    _check_base_decline(
        monkeypatch, base_checkpoint, _config(**_V1_DEFAULT_ATTENTION), (12, 0), "not Klein Base"
    )
    # Its own FP8 attention recipe cannot fall back to V1.
    _check_base_decline(monkeypatch, base_checkpoint, _config(), (12, 0), "not Klein Base")


def test_each_router_declines_the_other_checkpoint(
    monkeypatch, tmp_path, base_checkpoint, v1_base
) -> None:
    """route on a Klein Base variant and route_base on a klein variant decline on the DiT
    shape (the flow map), and fall back to their own V1 class under auto."""
    klein = _write_checkpoint(tmp_path / "klein")
    with pytest.raises(routing.NoTarget, match="FLUX.3-klein's"):
        routing.claim(_config_sm107(), base_checkpoint, (10, 7), import_target=lambda: _Target)
    with pytest.raises(routing.NoTarget, match="FLUX.3-klein-base's"):
        routing.claim(_config_sm107(), klein, (10, 7), import_target=lambda: _Target, base=True)
    monkeypatch.setenv(routing.ENV_VAR, "auto")
    assert _route(_config_sm107(), base_checkpoint, (10, 7)) is _V1
    assert _route_base(_config_sm107(), klein) is _V1Base
    monkeypatch.setenv(routing.ENV_VAR, "require")
    with pytest.raises(ValueError, match="DiT shape"):
        _route_base(_config_sm107(), klein)


def test_sm107_base_import_error_falls_back_under_auto(
    monkeypatch, base_checkpoint, v1_base
) -> None:
    def broken():
        raise ImportError("no Prims-TS NVFP4 QKV")

    warnings = []
    monkeypatch.setattr(routing.logger, "warning", warnings.append)
    monkeypatch.setenv(routing.ENV_VAR, "auto")
    config = _config_sm107()
    cls = routing.route_base(config, base_checkpoint, capability=(10, 7), import_target=broken)
    assert cls is _V1Base
    assert len(warnings) == 1 and "cannot be imported" in warnings[0]
    monkeypatch.setenv(routing.ENV_VAR, "require")
    with pytest.raises(ValueError, match="cannot be imported"):
        routing.route_base(config, base_checkpoint, capability=(10, 7), import_target=broken)


def test_base_claim_logs_the_base_class(monkeypatch, base_checkpoint, v1_base) -> None:
    infos = []
    monkeypatch.setattr(routing.logger, "info", infos.append)
    monkeypatch.setenv(routing.ENV_VAR, "require")

    class Flux3KleinBaseNvfp4Sm107Tp1Pipeline:
        pass

    cls = routing.route_base(
        _config_sm107(),
        base_checkpoint,
        capability=(10, 7),
        import_target=lambda: Flux3KleinBaseNvfp4Sm107Tp1Pipeline,
    )
    assert cls is Flux3KleinBaseNvfp4Sm107Tp1Pipeline
    assert infos == [
        f"FLUX.3: {routing.ENV_VAR}=require, building the V2 target "
        "Flux3KleinBaseNvfp4Sm107Tp1Pipeline"
    ]


def test_registry_routes_klein_base_through_route_base(monkeypatch) -> None:
    """The V1 edit: Flux3ModularPipeline's router is a thin hook that calls route_base."""
    from tensorrt_llm._torch.visual_gen.models.flux3 import pipeline_flux3
    from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY

    entry = PIPELINE_REGISTRY[routing.BASE_PIPELINE_CLASS_NAME]
    assert entry.pipeline_cls is pipeline_flux3.Flux3Pipeline
    assert entry.router is pipeline_flux3._route_klein_base
    calls = []
    monkeypatch.setattr(routing, "route_base", lambda *args: calls.append(args) or _V1Base)
    assert entry.router("config", "/checkpoint") is _V1Base
    assert calls == [("config", "/checkpoint")]
    # The klein router is untouched: it calls route.
    assert PIPELINE_REGISTRY[routing.PIPELINE_CLASS_NAME].router is pipeline_flux3._route_klein


def test_real_klein_base_checkpoint_layout_is_claimed() -> None:
    """The CI Klein Base checkpoint's variants/nvfp4 files match the Klein Base claim, and not
    klein's (skipped without it)."""
    import os

    if not os.path.isdir(f"{KLEIN_BASE}/variants/nvfp4"):
        pytest.skip("klein-base checkpoint not available")
    routing._check_identity(_config(), KLEIN_BASE, base=True)
    with pytest.raises(routing.NoTarget, match="DiT shape"):
        routing._check_identity(_config(), KLEIN_BASE)
