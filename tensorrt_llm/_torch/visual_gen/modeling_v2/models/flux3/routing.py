# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing of FLUX.3-klein (``Flux3DistilledModularPipeline``) and FLUX.3-klein-base
(``Flux3ModularPipeline``) between V1 and V2.

FLUX.3 is a partial migration: the built-in (V1) pipeline keeps serving every deployment, and
a V2 target serves the one it was written for when the user opts in with
``TLLM_VISUALGEN_MODELING2_FLUX3``. Each target is written for one GPU architecture (`TARGETS`,
keyed by compute capability), so the device selects which target may claim the deployment:

* unset, ``0`` or ``off`` -- V1, and nothing of V2 beyond this module is imported;
* ``1`` or ``auto`` -- the device's V2 target when it claims the deployment, V1 otherwise;
* ``require`` -- the device's V2 target, or a ``ValueError`` stating why it declined.

`route` is the registry's family router (``pipeline_registry.register_pipeline(...,
router=...)``) for ``Flux3DistilledModularPipeline``, and `route_base` the one for
``Flux3ModularPipeline``. Klein Base is the same DiT without the flow map; a target serves it in
its Klein Base mode (`Target.base_cls`) where it has one. Each router runs on every rank before
model construction and reads only what every rank shares: the checkpoint, the pipeline
config and the device. The target is chosen from facts that fix which code runs -- the
checkpoint variant and its precision layout, the GPU, the parallel layout, the features the
target does not implement, and the attention recipe whose kernel it owns. Tuning knobs (warmup
shapes, CUDA graphs) are not routing inputs.

The claim checks run before the target's modeling code is imported, and that import is the
last step: a missing or broken native op (``ImportError``) is then one more reason to decline,
so ``auto`` falls back to V1 with a warning instead of failing (``require`` still raises).

One recipe exists only on the sm_120 target: FLASHINFER attention with per-tensor FP8 Q/K/V
(``qk_dtype='fp8'``, ``v_dtype='fp8'``, block sizes 0). ``VisualGenArgs`` accepts it only
while this variable opts in, and a deployment the targets decline with it raises here rather
than building a V1 pipeline that cannot run it; with the switch set, that holds for Klein Base
too. The sm_107 target runs V1's default attention (VANILLA, unquantized), so a deployment it
declines falls back to V1 under ``auto``.
"""

from __future__ import annotations

import enum
import json
import os
import re
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, Tuple

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
    from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline

#: The opt-in switch.
ENV_VAR = "TLLM_VISUALGEN_MODELING2_FLUX3"
#: The pipeline ``_class_name`` this router is registered for.
PIPELINE_CLASS_NAME = "Flux3DistilledModularPipeline"
#: The pipeline ``_class_name`` `route_base` is registered for (FLUX.3-klein-base).
BASE_PIPELINE_CLASS_NAME = "Flux3ModularPipeline"

#: FLASHINFER per-tensor FP8 Q/K/V: (backend, qk dtype, v dtype, block sizes, smooth_k,
#: smooth_v, VC attention, sparse). Only the sm_120 target runs it.
V2_ONLY_ATTENTION = ("FLASHINFER", "fp8", "fp8", (0, 0, 0), False, False, False, False)
#: V1's default attention, in the same fields: torch SDPA, unquantized, not sparse.
V1_DEFAULT_ATTENTION = ("VANILLA", None, None, None, None, None, None, False)

_PACKAGE = "tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3"


class Target(NamedTuple):
    """One V2 target: its pipeline class and the attention recipe it runs."""

    module: str  # imported only once the claim checks pass
    cls: str
    attention: tuple  # V2_ONLY_ATTENTION's fields
    attention_doc: str  # the recipe in config terms, for the decline message
    #: The module's pipeline class for Klein Base (`route_base`), or None: Klein Base runs V1.
    base_cls: Optional[str] = None


#: The V2 targets by compute capability. Each serves FLUX.3-klein ``variants/nvfp4`` on one GPU,
#: compiled block by block; they differ in the GPU and the attention they run. The sm_107 target
#: also serves FLUX.3-klein-base ``variants/nvfp4`` (its Klein Base mode, ``base_cls``).
TARGETS = {
    (12, 0): Target(
        module=f"{_PACKAGE}.flux3_klein_nvfp4__sm_120__tp1.pipeline",
        cls="Flux3KleinNvfp4Sm120Tp1Pipeline",
        attention=V2_ONLY_ATTENTION,
        attention_doc=(
            "its own per-tensor FP8 E4M3 attention: attention_config.backend='FLASHINFER' with "
            "quant_attention_config qk_dtype='fp8', v_dtype='fp8', no block sizes, smoothing, VC "
            "or sparse attention"
        ),
    ),
    (10, 7): Target(
        module=f"{_PACKAGE}.flux3_klein_nvfp4__sm_107__tp1.pipeline",
        cls="Flux3KleinNvfp4Sm107Tp1Pipeline",
        attention=V1_DEFAULT_ATTENTION,
        attention_doc=(
            "V1's default attention: attention_config.backend='VANILLA' with no "
            "quant_attention_config and no sparse attention"
        ),
        base_cls="Flux3KleinBaseNvfp4Sm107Tp1Pipeline",
    ),
}


class Mode(str, enum.Enum):
    OFF = "off"
    AUTO = "auto"
    REQUIRE = "require"


_MODE_VALUES = {
    "": Mode.OFF,
    "0": Mode.OFF,
    "off": Mode.OFF,
    "1": Mode.AUTO,
    "auto": Mode.AUTO,
    "require": Mode.REQUIRE,
}


def mode() -> Mode:
    """The opt-in mode from ``TLLM_VISUALGEN_MODELING2_FLUX3``."""
    value = os.environ.get(ENV_VAR, "").strip().lower()
    if value not in _MODE_VALUES:
        raise ValueError(
            f"{ENV_VAR}={os.environ[ENV_VAR]!r}: expected one of 0/off (V1), 1/auto (V2 where "
            "it applies, else V1) or require (V2 or an error)"
        )
    return _MODE_VALUES[value]


class NoTarget(Exception):
    """No V2 target claims this deployment; the message says why."""


# ---------------------------------------------------------------------------------------------
# Identity: the checkpoint variant and its precision layout.
# ---------------------------------------------------------------------------------------------

#: The variant directory the target loads, and its BFL config's DiT shape:
#: (hidden, heads, depth, depth_single, mlp_ratio, axes_dim, theta, in_channels, out_modes,
#: flow_map, image_rope_scale).
VARIANT = "nvfp4"
_DIT_SHAPE = (
    3072,
    24,
    5,
    28,
    3.0,
    (32, 32, 32, 32),
    10000,
    (("image", 128), ("image_cond", 128), ("text", 20480)),
    ("image",),
    True,
    0.5,
)
#: FLUX.3-klein-base's DiT shape: the same DiT without the flow map (its config.json has no
#: ``flow_map``).
_BASE_DIT_SHAPE = (*_DIT_SHAPE[:9], False, *_DIT_SHAPE[10:])

#: The blocks the variant keeps BF16 (all six projections excluded from NVFP4); every other
#: block is NVFP4. weights.py loads exactly this layout.
_BF16_BLOCKS = frozenset(
    {"content_mode_blocks.image.0"}
    | {f"single_blocks.{i}" for i in range(24, 28)}
    | {f"txt_mode_blocks.{i}" for i in range(5)}
)
_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "attn_out", "mlp_in", "mlp_out")
_BLOCK = re.compile(r"^((?:content_mode_blocks\.\w+|txt_mode_blocks|single_blocks)\.\d+)\.(\w+)$")


def _read_json(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        raise NoTarget(f"{path} not found") from None
    except (OSError, json.JSONDecodeError) as error:
        raise NoTarget(f"cannot read {path}: {error}") from None


def _dit_shape(bfl_config: dict) -> tuple:
    dit = bfl_config.get("dit") or {}
    return (
        dit.get("hidden"),
        dit.get("heads"),
        dit.get("depth"),
        dit.get("depth_single"),
        float(dit.get("mlp_ratio") or 0.0),
        tuple(dit.get("axes_dim") or ()),
        dit.get("theta"),
        tuple(sorted(dict(dit.get("in_channels") or {}).items())),
        tuple(dit.get("out_modes") or ()),
        bool(dit.get("flow_map", False)),
        dit.get("image_rope_scale"),
    )


def bf16_blocks(exclude_modules) -> frozenset | str:
    """The blocks a variant keeps BF16 (all six projections excluded), or the name of a block
    whose projections are split between BF16 and NVFP4."""
    excluded: dict[str, set[str]] = {}
    for name in exclude_modules or ():
        match = _BLOCK.match(name)
        if match is not None and match.group(2) in _PROJECTIONS:
            excluded.setdefault(match.group(1), set()).add(match.group(2))
    for block, projections in sorted(excluded.items()):
        if len(projections) != len(_PROJECTIONS):
            return block
    return frozenset(excluded)


def _check_identity(
    config: DiffusionPipelineConfig, checkpoint_dir: str, *, base: bool = False
) -> None:
    variant = config.extra_attrs.get("variant")
    if variant != VARIANT:
        raise NoTarget(f"pipeline_config.variant is {variant!r}; the target loads {VARIANT!r}")
    directory = os.path.join(checkpoint_dir, "variants", VARIANT)
    shape = _dit_shape(_read_json(os.path.join(directory, "config.json")))
    if base:
        if shape != _BASE_DIT_SHAPE:
            raise NoTarget(
                f"variants/{VARIANT} DiT shape {shape}; the target's Klein Base mode is "
                "FLUX.3-klein-base's (FLUX.3-klein's DiT without the flow map)"
            )
    elif shape != _DIT_SHAPE:
        raise NoTarget(f"variants/{VARIANT} DiT shape {shape}; the target is FLUX.3-klein's")
    quantization = _read_json(os.path.join(directory, "hf_quant_config.json")).get("quantization")
    quantization = quantization or {}
    if quantization.get("quant_algo") != "NVFP4" or quantization.get("group_size", 16) != 16:
        raise NoTarget(f"variants/{VARIANT} is not static NVFP4 with 16-element blocks")
    layout = bf16_blocks(quantization.get("exclude_modules"))
    if isinstance(layout, str):
        raise NoTarget(f"variants/{VARIANT} splits block {layout} between BF16 and NVFP4")
    if layout != _BF16_BLOCKS:
        raise NoTarget(
            f"variants/{VARIANT} keeps blocks {sorted(layout)} BF16; the target loads the klein "
            "layout (image.0, single_blocks.24-27 and the text blocks BF16)"
        )
    if config.dynamic_weight_quant or config.force_dynamic_quantization:
        raise NoTarget("dynamic weight quantization is set; the target loads static NVFP4")


# ---------------------------------------------------------------------------------------------
# Deployment: device, parallelism, features and engine choices.
# ---------------------------------------------------------------------------------------------


class EngineChoices(NamedTuple):
    """The deployment settings that fix which code the target would run."""

    attention: tuple  # V2_ONLY_ATTENTION's fields
    torch_compile: tuple  # (enable, fullgraph)
    parallel: tuple  # every parallel size
    runtime_lora: bool
    cache: bool
    cpu_offload: bool
    nvfp4_vae: bool


def attention_recipe(config: Any) -> tuple:
    """(backend, qk dtype, v dtype, block sizes, smooth_k, smooth_v, VC, sparse) of a
    pipeline config's (``attention``) or ``VisualGenArgs``' (``attention_config``) attention."""
    attention = getattr(config, "attention", None)
    if attention is None:
        attention = config.attention_config
    quant = attention.quant_attention_config
    return (
        attention.backend,
        None if quant is None else quant.qk_dtype,
        None if quant is None else quant.v_dtype,
        None if quant is None else (quant.q_block_size, quant.k_block_size, quant.v_block_size),
        None if quant is None else bool(quant.smooth_k),
        None if quant is None else bool(quant.smooth_v),
        None if quant is None else bool(getattr(quant, "vc_attention", False)),
        attention.sparse_attention_config is not None,
    )


def engine_choices(config: DiffusionPipelineConfig) -> EngineChoices:
    parallel = config.parallel
    return EngineChoices(
        attention=attention_recipe(config),
        torch_compile=(config.torch_compile.enable, config.torch_compile.enable_fullgraph),
        parallel=(
            parallel.cfg_size,
            parallel.ulysses_size,
            parallel.ring_size,
            *parallel.attn2d_size,
            parallel.tp_size,
            parallel.parallel_vae_size,
            getattr(parallel, "text_encoder_tp_size", 1),
        ),
        runtime_lora=config.runtime_lora is not None,
        cache=config.cache is not None,
        cpu_offload=bool(config.cpu_offload_config.enable),
        nvfp4_vae=config.vae_conv_quant_config is not None,
    )


def _check_engine(engine: EngineChoices, target: Target) -> None:
    if engine.attention != target.attention:
        raise NoTarget(f"attention {engine.attention}; the target runs {target.attention_doc}")
    if engine.torch_compile != (True, False):
        raise NoTarget(
            f"torch_compile (enable, enable_fullgraph) = {engine.torch_compile}; the target's "
            "blocks are compiled one by one (enable=True, enable_fullgraph=False)"
        )
    if any(size != 1 for size in engine.parallel):
        raise NoTarget(f"parallel sizes {engine.parallel}; the target runs on one GPU")
    for name, on in (
        ("runtime_lora_config", engine.runtime_lora),
        ("cache_config (step caching)", engine.cache),
        ("cpu_offload_config", engine.cpu_offload),
        ("vae_config.quant_conv_config (NVFP4 VAE)", engine.nvfp4_vae),
    ):
        if on:
            raise NoTarget(f"{name} is set; the target does not implement it")


def _device_capability() -> Optional[Tuple[int, int]]:
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability()


def claim(
    config: DiffusionPipelineConfig,
    checkpoint_dir: str,
    capability: Optional[Tuple[int, int]],
    import_target: Optional[Callable[[], type]] = None,
    *,
    base: bool = False,
) -> type:
    """The target pipeline class for this deployment, or ``NoTarget`` saying why not.

    The device's compute capability selects the target (`TARGETS`). Every check runs before
    the target is imported; the import is last, and its ``ImportError`` (a build without the
    target's native ops, a missing dependency) is a ``NoTarget`` too, chained to the error.
    ``import_target`` replaces the import in tests. ``base``: the deployment is Klein Base
    (`route_base`), which only a target with a Klein Base mode (``Target.base_cls``) claims,
    for the Klein Base DiT shape.
    """
    target = TARGETS.get(capability)
    if target is None:
        supported = ", ".join(f"sm_{major}{minor}" for major, minor in TARGETS)
        raise NoTarget(f"compute capability {capability}; the FLUX.3 V2 targets run on {supported}")
    if base and target.base_cls is None:
        raise NoTarget(
            f"the sm_{capability[0]}{capability[1]} target serves FLUX.3-klein (flow map) only, "
            "not Klein Base"
        )
    _check_identity(config, checkpoint_dir, base=base)
    _check_engine(engine_choices(config), target)
    try:
        return (import_target or (lambda: _import_target(target, base=base)))()
    except ImportError as error:
        raise NoTarget(f"the target cannot be imported: {error}") from error


def _import_target(target: Target, *, base: bool = False) -> type:
    import importlib

    return getattr(importlib.import_module(target.module), target.base_cls if base else target.cls)


def _v1_pipeline(config: DiffusionPipelineConfig) -> type:
    from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import Flux3DistilledPipeline

    return Flux3DistilledPipeline.resolve_variant(config)


def _v1_base_pipeline(config: DiffusionPipelineConfig) -> type:
    from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import Flux3Pipeline

    return Flux3Pipeline.resolve_variant(config)


def route(
    config: DiffusionPipelineConfig,
    checkpoint_dir: str,
    *,
    capability: Optional[Tuple[int, int]] = None,
    import_target: Optional[Callable[[], type]] = None,
) -> type[BasePipeline]:
    """The pipeline class to build for a ``Flux3DistilledModularPipeline`` checkpoint.

    ``capability`` and ``import_target`` replace the device query and the target import in
    tests.
    """
    return _route(config, checkpoint_dir, capability, import_target, base=False)


def route_base(
    config: DiffusionPipelineConfig,
    checkpoint_dir: str,
    *,
    capability: Optional[Tuple[int, int]] = None,
    import_target: Optional[Callable[[], type]] = None,
) -> type[BasePipeline]:
    """The pipeline class to build for a ``Flux3ModularPipeline`` (FLUX.3-klein-base)
    checkpoint: `route`'s switch and checks, with the target's Klein Base mode and V1's
    ``Flux3Pipeline`` as the fallback.

    ``capability`` and ``import_target`` replace the device query and the target import in
    tests.
    """
    return _route(config, checkpoint_dir, capability, import_target, base=True)


def _route(
    config: DiffusionPipelineConfig,
    checkpoint_dir: str,
    capability: Optional[Tuple[int, int]],
    import_target: Optional[Callable[[], type]],
    *,
    base: bool,
) -> type[BasePipeline]:
    v1_pipeline = _v1_base_pipeline if base else _v1_pipeline
    selected = mode()
    if selected is Mode.OFF:
        return v1_pipeline(config)
    if capability is None:
        capability = _device_capability()
    try:
        target = claim(config, checkpoint_dir, capability, import_target, base=base)
    except NoTarget as why:
        if selected is Mode.REQUIRE:
            raise ValueError(
                f"{ENV_VAR}=require, but no FLUX.3 V2 target claims this deployment: {why}"
            ) from None
        if attention_recipe(config) == V2_ONLY_ATTENTION:
            raise ValueError(
                "FLASHINFER attention with per-tensor FP8 Q/K/V (qk_dtype='fp8', v_dtype='fp8') "
                "runs only on the FLUX.3 V2 target, which declines this deployment: "
                f"{why}. Choose another attention recipe."
            ) from None
        message = f"FLUX.3 V2 target declines this deployment ({why}); using the V1 pipeline"
        if isinstance(why.__cause__, ImportError):
            # The deployment is the target's, but its code cannot be imported.
            logger.warning(message)
        else:
            logger.info(message)
        return v1_pipeline(config)
    logger.info(f"FLUX.3: {ENV_VAR}={selected.value}, building the V2 target {target.__name__}")
    return target
