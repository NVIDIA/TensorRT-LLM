# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the FLUX.3 V1/V2 router (``modeling_v2/models/flux3/routing.py``).

The claim, each decline, the ``ImportError`` fallback, V1 when the opt-in is unset, the
``require`` errors, the V2-only attention recipe and the registry hook. The
device and the target import are injected, so nothing here needs a GPU or the target's
native ops.
"""

import json
import sys
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3 import routing

KLEIN = "/home/scratch.trt_llm_data_ci/llm-models/flux-3-image-klein"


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
        algorithm="default",
        qk_dtype="fp8",
        v_dtype="fp8",
        v_scale_granularity="per_tensor",
        ignore=[],
        ignore_steps=[],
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


def test_off_imports_no_target_module(monkeypatch) -> None:
    """Unset: the real V1 class, and neither the target nor the catalog is imported."""
    monkeypatch.delenv(routing.ENV_VAR, raising=False)
    for name in list(sys.modules):
        if name.startswith(routing.TARGET_MODULE.rsplit(".", 1)[0]):
            monkeypatch.delitem(sys.modules, name)
    from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import Flux3DistilledPipeline

    cls = routing.route(_config(), "/nonexistent", capability=(12, 0))
    assert cls is Flux3DistilledPipeline.resolve_variant(_config())
    assert routing.TARGET_MODULE not in sys.modules


def test_bad_opt_in_value_raises(monkeypatch, checkpoint, v1) -> None:
    monkeypatch.setenv(routing.ENV_VAR, "yes")
    with pytest.raises(ValueError, match="expected one of"):
        _route(_config(), checkpoint)


_NON_FP8_ATTENTION = {
    "attention.backend": "TRTLLM",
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
        "per-channel-v",
        {"attention.quant_attention_config.v_scale_granularity": "per_channel"},
        {},
        (12, 0),
        "attention",
    ),  # fmt: skip
    (
        "sage",
        {"attention.quant_attention_config.algorithm": "sage"},
        {},
        (12, 0),
        "attention",
    ),  # fmt: skip
    (
        "ignore-steps",
        {"attention.quant_attention_config.ignore_steps": [0]},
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
    root = _write_checkpoint(tmp_path, **ckpt)
    config = _config(**overrides)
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
    monkeypatch.setattr(routing, "_check_engine", lambda engine: None)
    monkeypatch.setenv(routing.ENV_VAR, "auto")

    def broken():
        raise ImportError("no target")

    config = _config(**_NON_FP8_ATTENTION)
    assert routing.route(config, checkpoint, capability=(12, 0), import_target=broken) is _V1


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
    assert PIPELINE_REGISTRY["Flux3ModularPipeline"].router is None


@pytest.mark.parametrize(
    "opt_in,sm,accepted",
    [(None, 120, False), ("0", 120, False), ("auto", 120, True), ("require", 120, True),
     ("auto", 100, False), ("auto", 90, False)],
)  # fmt: skip
def test_args_offer_the_v2_only_recipe_only_with_the_opt_in_on_sm120(
    monkeypatch, opt_in, sm, accepted
) -> None:
    """VisualGenArgs accepts FLASHINFER (fp8, fp8, per_tensor) only with the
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
