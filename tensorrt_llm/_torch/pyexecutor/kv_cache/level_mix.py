# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level plan of ``kv_cache_config.level_mix`` for KV cache manager v2.

A cache level is one hardware tier at one precision: ``gpu.hi``, ``gpu.lo``, ``host.hi``,
``host.lo``, ``disk.hi``, ``disk.lo``. The levels of one hardware form a level group.

This module turns the user's settings and what the model declares into a :class:`LevelPlan`:

- the levels that are built, in cache-level order, each with its size;
- the direct-transfer matrix: the level pairs a page may move between in one hop, and what
  that hop does to the page;
- the routes: where the pages of a full level go, and the GPU level a page returns to;
- or a start-up error that says what to change.

It imports nothing but the standard library, so a configuration can be resolved and tested
without a GPU. The manager hands the plan to the native cache manager; nothing here does.

Extending it:

- a new mode is one row in :data:`MODE_PRESETS`;
- a new hardware tier is one member of :class:`Hardware`, placed by temperature (plus the
  ``<hardware>_lo_fraction`` field of the configuration class, which is read by name);
- a new low-precision format or a new policy is not known here at all: only names pass through.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union


# --------------------------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------------------------


class Hardware(str, Enum):
    """A hardware tier, listed from warm to cold. Its levels form one level group."""

    GPU = "gpu"
    HOST = "host"
    DISK = "disk"


class Precision(str, Enum):
    """Precision of a level. A level group holds at most one of each, high first."""

    HI = "hi"
    LO = "lo"


class Conversion(str, Enum):
    """What one direct transfer does to the bytes of a page.

    The native names of the same five operations are, in this order: raw copy, encode high,
    decode high, encode low, decode low.
    """

    COPY = "copy"  # both levels hold the same blob
    PACK = "pack"  # gpu.hi pools -> blob of a high-precision level, lossless
    UNPACK = "unpack"  # blob of a high-precision level -> gpu.hi pools
    ENCODE = "encode"  # gpu.hi pools -> low-precision blob; the only step that loses precision
    DECODE = "decode"  # low-precision blob -> gpu.hi pools


class HotPressure(str, Enum):
    """Where gpu.hi sends pages when it is full and both precisions exist below it."""

    KEEP_PRECISION = "keep_precision"  # high-precision levels; low-precision ones if there is none
    DEMOTE_FIRST = "demote_first"  # low-precision levels, gpu.lo first


HARDWARE_ORDER: Tuple[Hardware, ...] = tuple(Hardware)
# Hardware whose levels attention reads in place.
READABLE_HARDWARE: FrozenSet[Hardware] = frozenset({Hardware.GPU})
DROP = "drop"


def level_name(hardware: Hardware, precision: Precision) -> str:
    """The one place that spells a level name, for example ``gpu.hi``."""
    return f"{hardware.value}.{precision.value}"


ALL_LEVEL_NAMES: Tuple[str, ...] = tuple(
    level_name(hardware, precision) for hardware in HARDWARE_ORDER for precision in Precision
)
GPU_HI = level_name(Hardware.GPU, Precision.HI)  # cache level 0: new tokens are written here
GPU_LO = level_name(Hardware.GPU, Precision.LO)


def parse_level_name(name: str) -> Tuple[Hardware, Precision]:
    hardware, _, precision = str(name).partition(".")
    try:
        return Hardware(hardware), Precision(precision)
    except ValueError:
        raise ValueError(
            f"kv_cache_config.level_mix names an unknown level {name!r}; "
            f"levels are {list(ALL_LEVEL_NAMES)}."
        ) from None


# --------------------------------------------------------------------------------------------
# Input 1: the user's settings
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModePreset:
    """What a mode decides. A field the user leaves unset takes the value from here."""

    gpu_lo: float  # share of the GPU budget given to gpu.lo; 0 = the mode builds no gpu.lo
    # Low-precision share of every hardware below the GPU. A number is fixed by the mode.
    # None lets the user choose, and defaults to the share of the next warmer hardware, so
    # that a page keeps its precision when it leaves the GPU.
    cold_lo: Optional[float]
    policy: Optional[str]  # the only policy the mode runs with; None = the user must name one
    hot_pressure: HotPressure


MODE_PRESETS: Dict[str, ModePreset] = {
    "offload": ModePreset(0.0, 0.0, "none", HotPressure.KEEP_PRECISION),
    "cold_page": ModePreset(0.0, 1.0, "none", HotPressure.KEEP_PRECISION),
    "no_requant_cold_page": ModePreset(0.7, 1.0, "none", HotPressure.DEMOTE_FIRST),
    "first_last_n": ModePreset(0.7, None, "first_last_n", HotPressure.KEEP_PRECISION),
    "policy": ModePreset(0.7, None, None, HotPressure.KEEP_PRECISION),
}


@dataclass(frozen=True)
class LevelMixSettings:
    """The part of ``kv_cache_config.level_mix`` the plan depends on, as plain data."""

    mode: str
    # Low-precision share per hardware; a missing hardware or None takes the mode's value.
    lo_fraction: Mapping[Union[Hardware, str], Optional[float]] = field(default_factory=dict)
    policy: Optional[str] = None  # policy name; None takes the mode's policy
    low_format: str = "auto"
    # Route override: level name -> destinations in the order they are tried; "drop" ends it.
    pressure_order: Mapping[str, Sequence[str]] = field(default_factory=dict)
    # Matrix override: direct transfers (from, to) that are not allowed.
    deny: Sequence[Tuple[str, str]] = ()
    # Where gpu.hi sends pages when both precisions exist below it; None takes the mode's value.
    hot_pressure: Optional[Union["HotPressure", str]] = None
    # Transition-matrix overrides of the user (rules.transitions): "<from>-><to>" -> pressure | algorithm |
    # both | return | forbidden. See level_mix_matrix.py.
    transitions: Mapping[str, str] = field(default_factory=dict)
    # The matrix cells the policy class defines (its requires_transfers and transition_overrides), in the
    # same spelling; filled by the manager from the registered class.
    policy_cells: Mapping[str, str] = field(default_factory=dict)
    # The method's own default shares (its ``default_lo_fraction``: hardware -> low-precision share), for the
    # shares ``lo_fraction`` leaves out; a hardware that is missing or None takes the mode's preset. Filled by
    # the manager from the configured method (level_mix_wiring.method_default_shares).
    default_lo_fraction: Mapping[Union[Hardware, str], Optional[float]] = field(default_factory=dict)
    # The method's name, for the start-up log ("default of <method>"); empty: the mode's name is used.
    method: str = ""


def settings_from_config(level_mix_config: object) -> LevelMixSettings:
    """Read the settings from the ``KvLevelMixConfig`` model, one fraction field per hardware."""
    policy = level_mix_config.policy
    rules = level_mix_config.rules
    return LevelMixSettings(
        mode=level_mix_config.mode,
        lo_fraction={
            hardware: getattr(level_mix_config, f"{hardware.value}_lo_fraction")
            for hardware in HARDWARE_ORDER
        },
        policy=None if policy is None else policy.name,
        low_format=level_mix_config.low_format,
        pressure_order={src: tuple(order) for src, order in rules.pressure_order.items()},
        # The configuration class has no deny list (the native table has one conversion rule).
        deny=tuple((src, dst) for src, dst in getattr(rules, "deny", ())),
        hot_pressure=getattr(rules, "hot_pressure", None),
        transitions=dict(getattr(rules, "transitions", None) or {}),
    )


@dataclass(frozen=True)
class ResolvedSettings:
    """The settings after the mode's preset was applied."""

    mode: str
    lo_fraction: Mapping[Hardware, float]  # every hardware
    policy: str
    hot_pressure: HotPressure
    # Per hardware, where its share comes from: "given" (the user wrote it: pinned) or "default of <method>".
    lo_source: Mapping[Hardware, str] = field(default_factory=dict)


def resolve_settings(settings: LevelMixSettings) -> ResolvedSettings:
    """Apply the mode's preset to the unset fields and check that the rest agrees with the mode."""
    preset = MODE_PRESETS.get(settings.mode)
    if preset is None:
        raise ValueError(
            f"kv_cache_config.level_mix.mode={settings.mode!r} is not a mode; "
            f"modes are {list(MODE_PRESETS)}."
        )
    hot, cold = HARDWARE_ORDER[0], HARDWARE_ORDER[1:]
    given = {
        Hardware(hardware): float(value)
        for hardware, value in settings.lo_fraction.items()
        if value is not None
    }
    # What the user wrote pins a share; what is left out is the METHOD's own default (its
    # ``default_lo_fraction``), and where the method does not decide a hardware, the mode's preset.
    method = settings.method or settings.mode
    own = {
        Hardware(hardware): float(value)
        for hardware, value in settings.default_lo_fraction.items()
        if value is not None
    }
    fractions: Dict[Hardware, float] = {}
    sources: Dict[Hardware, str] = {}
    for position, hardware in enumerate(HARDWARE_ORDER):
        if hardware in given or hardware in own:
            pinned = hardware in given
            value = given[hardware] if pinned else own[hardware]
            if value < 0 or value > 1 or (hardware is hot and value == 1):
                limit = "less than 1 (gpu.hi cannot be empty)" if hardware is hot else "at most 1"
                what = (
                    f"kv_cache_config.level_mix.{hardware.value}_lo_fraction={value:g}"
                    if pinned
                    else f"default_lo_fraction[{hardware.value!r}]={value:g} of the method {method!r}"
                )
                raise ValueError(f"{what} is out of range; it must be at least 0 and {limit}.")
            source = "given" if pinned else f"default of {method}"
        elif hardware is hot:
            value, source = preset.gpu_lo, f"default of {method}"
        elif preset.cold_lo is None:
            warmer = HARDWARE_ORDER[position - 1]
            value, source = fractions[warmer], f"default of {method}: the share of {warmer.value}"
        else:
            value, source = preset.cold_lo, f"default of {method}"
        fractions[hardware] = value
        sources[hardware] = source

    prefix = f"kv_cache_config.level_mix.mode={settings.mode!r}"
    cold_fields = " and ".join(f"{hardware.value}_lo_fraction" for hardware in cold)
    if preset.gpu_lo == 0 and fractions[hot] != 0:
        raise ValueError(f"{prefix} builds no gpu.lo level; gpu_lo_fraction must be 0 or unset.")
    if preset.cold_lo is not None and any(fractions[hw] != preset.cold_lo for hw in cold):
        cold_names = " and ".join(hardware.value for hardware in cold)
        if preset.cold_lo == 0:
            what = "every level" if preset.gpu_lo == 0 else f"{cold_names} pages"
            raise ValueError(
                f"{prefix} stores {what} in high precision; {cold_fields} must be 0 or unset."
            )
        # The cold-page method alone (no low GPU level) may keep a high-precision level below the GPU: its
        # first N / last N window fills it (kv_cache_compression_config.mixed_precision_first_n / last_n). The
        # share is accepted here; a manager that is built without the window refuses it
        # (level_mix_wiring.check_cold_page_levels).
        if preset.gpu_lo > 0 or any(fractions[hw] <= 0 for hw in cold):
            raise ValueError(
                f"{prefix} stores {cold_names} pages in low precision; {cold_fields} must be "
                f"{preset.cold_lo:g} or unset. Use mode='policy' for another layout."
            )
    if preset.gpu_lo > 0 and fractions[hot] == 0:
        raise ValueError(
            f"{prefix} needs a gpu.lo level; gpu_lo_fraction must be greater than 0."
        )

    policy = settings.policy if settings.policy is not None else preset.policy
    if policy is None:
        raise ValueError(f"{prefix} requires level_mix.policy.")
    if preset.policy == "none" and policy != "none":
        raise ValueError(
            f"{prefix} runs without a policy; got policy.name={policy!r}. Use mode='policy'."
        )
    if preset.policy not in (None, "none") and policy != preset.policy:
        raise ValueError(f"{prefix} takes only the {preset.policy} policy.")

    _check_rules(settings)
    hot_pressure = preset.hot_pressure
    if settings.hot_pressure is not None:
        try:
            hot_pressure = HotPressure(settings.hot_pressure)
        except ValueError:
            raise ValueError(
                f"kv_cache_config.level_mix.rules.hot_pressure={settings.hot_pressure!r} is not "
                f"one of {[member.value for member in HotPressure]}."
            ) from None
    return ResolvedSettings(settings.mode, fractions, policy, hot_pressure, sources)


def _check_rules(settings: LevelMixSettings) -> None:
    """Checks of the overrides that do not depend on which levels are built."""
    for src, order in settings.pressure_order.items():
        parse_level_name(src)
        if not order:
            raise ValueError(
                f"level_mix.rules.pressure_order[{src!r}] is empty; write ['drop'] to drop pages."
            )
        if DROP in list(order)[:-1]:
            raise ValueError(
                f"level_mix.rules.pressure_order[{src!r}]: 'drop' must be the last entry."
            )
        names = [name for name in order if name != DROP]
        for name in names:
            parse_level_name(name)
        if src in names or len(set(names)) != len(names):
            raise ValueError(
                f"level_mix.rules.pressure_order[{src!r}] repeats a level or names itself."
            )
    for src, dst in settings.deny:
        parse_level_name(src)
        parse_level_name(dst)
        if src == dst:
            raise ValueError(
                f"level_mix.rules.deny has [{src!r}, {dst!r}]: from and to must differ."
            )
    from .level_mix_matrix import check_transition_rules

    check_transition_rules(settings.transitions)


# --------------------------------------------------------------------------------------------
# Input 2: what the model declares
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Layer:
    """One layer of a life cycle, as far as low precision is concerned."""

    converts: bool  # the low-precision format converts this layer's pages
    read_in_gpu_lo: bool = True  # attention can read the converted page in place in gpu.lo


@dataclass(frozen=True)
class LifeCycle:
    """One layer group of the model. Its pages change level together."""

    name: str
    layers: Tuple[Layer, ...]


@dataclass(frozen=True)
class LowFormat:
    """One low-precision page format the model's cache manager offers."""

    name: str
    # The connections through which attention on the GPU can read a page of this format: "convert"
    # (the default connection: the kernels read rows prepared for them), "direct" (a kernel of the
    # family reads both GPU levels). Connection names only; the piece (staging / gather) is the
    # reader's ``kind``. Empty: nothing on the GPU can read it: host and disk levels only.
    readers: FrozenSet[str] = frozenset()
    unsupported_reason: Optional[str] = None  # set when the format cannot serve this model
    # Class name of the codec provider that writes this format (the manager class creates it:
    # ``create_level_mix_codec_provider``). Empty: any provider is taken.
    provider: str = ""
    # Chosen only when ``low_format`` names it; ``auto`` passes it by.
    by_name: bool = False
    # ``auto`` takes it only when a low GPU level is built (it is the format of a GPU reader); for
    # host and disk levels alone ``auto`` passes it by, and the user can still name it.
    auto_needs_gpu_lo: bool = False


#: Main's NVFP4 cold-page pages: what cold-page compression stores on host and disk. No kernel
#: reads them on the GPU.
COLD_PAGE_BLOB = "cold_page_blob"
#: The level-0 bytes of a block, pool after pool (the lossless default codec): a low level that
#: loses nothing, for verification. Never chosen by ``auto``; a model declares it only when the
#: user names it.
RAW_FORMAT = "raw"


@dataclass(frozen=True)
class LevelMixFacts:
    """What is known about a deployment when the level-mix mode of a model family is decided.

    The executor fills it before any cache manager exists; a manager that is built without an
    executor fills it from its own arguments. The manager classes read it in
    ``level_mix_low_formats`` and ``level_mix_gpu_lo_unsupported_reasons``.
    """

    kv_cache_config: Optional[object] = None  # the KV cache configuration of the manager
    kv_dtype: Optional[object] = None  # dtype of cache level 0 (``tensorrt_llm.bindings.DataType``)
    attn_backend: Optional[str] = None  # ``llm_args.attn_backend``; None when the caller does not know it
    # Name of the attention backend class the built model resolved (it can differ from the argument: some
    # models force their backend); None when the caller does not know it.
    attn_backend_cls: Optional[str] = None
    sm_version: Optional[int] = None  # GPU generation (``get_sm_version()``)
    mixed_layer_dtypes: bool = False  # the KV cache layer specs have several dtypes
    separate_draft_kv: bool = False  # the draft layers of one-model speculation get their own manager
    chunked_prefill: bool = False  # prompts are prefilled in chunks
    cp_helix: bool = False  # HELIX context parallelism
    modeling_v2_target: bool = False  # a Modeling V2 target (model-private attention code) was selected
    head_dims: Tuple[int, ...] = ()  # head dim of every local attention layer; empty: not known
    kv_buffers: Optional[int] = None  # K / V buffers of the manager (layers x roles); None: not known
    # Layers of the model that read another layer's KV (``pretrained_config.num_kv_shared_layers``).
    num_kv_shared_layers: int = 0
    # The attention modules of the model that call their attention backend OUTSIDE main's mixed-precision
    # staging context, by class name (``level_mix_staging.attention_modules_outside_staging``); empty: every
    # module that owns an attention backend is main's ``Attention`` or ``MLA``; None: nobody looked (a
    # manager built without an executor), which is not judged.
    attention_outside_staging: Optional[Tuple[str, ...]] = None
    spec_config: Optional[object] = None  # the speculative decoding configuration
    sparse_attention_config: Optional[object] = None
    compression_config: Optional[object] = None  # the user's ``kv_cache_compression_config``
    # The manager that is being built, for what only its own constructor knows; None when the
    # executor asks before a manager exists.
    manager: Optional[object] = None


@dataclass(frozen=True)
class ModelDeclaration:
    """What the model's cache manager declares about low precision."""

    manager_name: str = "KVCacheManagerV2"
    low_formats: Tuple[LowFormat, ...] = ()  # best first
    life_cycles: Tuple[LifeCycle, ...] = ()


def resolve_low_format(
    name: str, model: ModelDeclaration, *, mode: str, low_levels: Sequence[str]
) -> LowFormat:
    """Pick the format of the low-precision levels (``low_levels`` is not empty).

    ``auto`` takes the model's first format that serves the levels. With gpu.lo: the first one
    attention can read on the GPU. Without gpu.lo: the first one nothing on the GPU reads, which
    is today's cold-page blob, so host and disk hold what cold-page compression stores on main;
    if the model declares none, its first format.
    """
    needs_reader = GPU_LO in low_levels
    if name == "auto":
        candidates = [
            candidate
            for candidate in model.low_formats
            if not candidate.by_name and (needs_reader or not candidate.auto_needs_gpu_lo)
        ]
        if not needs_reader:  # stable: the formats without a GPU reader first, each group in order
            candidates = sorted(candidates, key=lambda candidate: bool(candidate.readers))
        for candidate in candidates:
            if candidate.unsupported_reason is None and (candidate.readers or not needs_reader):
                return candidate
    else:
        declared = {candidate.name: candidate for candidate in model.low_formats}
        chosen = declared.get(name)
        if chosen is None:
            raise ValueError(
                f"kv_cache_config.level_mix.low_format={name!r} is not a registered "
                f"low-precision format; registered: {list(declared)}."
            )
        if chosen.unsupported_reason is not None:
            reason = f" {chosen.unsupported_reason}" if chosen.unsupported_reason else ""
            raise ValueError(
                f"kv_cache_config.level_mix.low_format={name!r} does not support this model "
                f"({model.manager_name}).{reason}"
            )
        if chosen.readers or not needs_reader:
            return chosen
    if needs_reader:
        raise ValueError(
            f"kv_cache_config.level_mix.mode={mode!r} builds a gpu.lo level, but "
            f"{model.manager_name} declares no low-precision KV format that attention can read "
            "on the GPU. Use mode='cold_page' (low precision on host and disk only) or "
            "mode='offload'."
        )
    raise ValueError(
        f"kv_cache_config.level_mix.mode={mode!r} builds the low-precision level(s) "
        f"{list(low_levels)}, but {model.manager_name} declares no low-precision KV format. "
        "Use mode='offload'."
    )


def converted_life_cycles(
    model: ModelDeclaration, low_format: str, *, gpu_lo_built: bool
) -> Tuple[str, ...]:
    """Names of the life cycles whose pages are converted in the low-precision levels.

    With gpu.lo, a layer is converted only if attention can read it there; the other layers
    keep their bytes in every low-precision level, so they return to gpu.hi without a decode.
    Without gpu.lo, every layer the format converts is converted.
    """
    converted = []
    for life_cycle in model.life_cycles:
        flags = [
            layer.converts and (layer.read_in_gpu_lo or not gpu_lo_built)
            for layer in life_cycle.layers
        ]
        if any(flags) and not all(flags):
            raise ValueError(
                "kv_cache_config.level_mix: a layer group (life cycle) holds both layers the "
                f"low-precision format {low_format!r} converts and layers it stores unchanged; "
                "KV cache manager v2 needs each layer group to be all one or all the other."
            )
        if any(flags):
            converted.append(life_cycle.name)
    return tuple(converted)


# --------------------------------------------------------------------------------------------
# The mode a model family can run
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EffectiveLevelMix:
    """The mode that runs for one model family and deployment, and why it differs from the request.

    A family that cannot read a low-precision GPU level, or has no low-precision format, runs
    with the levels it supports instead of refusing the engine:

    - ``no_requant_cold_page`` without a readable gpu.lo runs as ``cold_page`` (the same pages
      below the GPU);
    - ``first_last_n`` / ``policy`` without a readable gpu.lo run with every level below the GPU
      in high precision (as ``offload``): what the policy keeps in high precision is never
      stored in low precision;
    - any mode with a low-precision level on a family without a low-precision format runs with
      the same hardware levels, all in high precision.
    """

    requested_mode: str
    mode: str  # the requested mode, "cold_page" or "offload"
    settings: Optional[LevelMixSettings]  # of the mode that runs; None for "offload" (main's tiers)
    low_format: Optional[str]  # format of the low-precision levels; None when none is built
    reasons: Tuple[str, ...] = ()  # why the mode was narrowed; empty when it was not

    @property
    def changed(self) -> bool:
        return self.mode != self.requested_mode

    @property
    def has_low_level(self) -> bool:
        """Whether a low-precision level is built (a codec provider is needed)."""
        return self.settings is not None and self.mode != "offload"

    @property
    def has_gpu_lo(self) -> bool:
        return self.settings is not None and MODE_PRESETS[self.mode].gpu_lo > 0

    def describe(self) -> str:
        """One sentence for the start-up warning."""
        if not self.changed:
            return f"mode {self.mode!r} runs as asked"
        what = (
            "every cache level below the GPU stores high precision, as mode 'offload'"
            if self.mode == "offload"
            else "no low-precision GPU level; host and disk hold low-precision pages"
        )
        return (
            f"mode {self.requested_mode!r} runs as mode {self.mode!r} ({what}). Why: "
            + "; ".join(self.reasons)
        )


def _choose_low_format(
    name: str, model: ModelDeclaration, *, mode: str, needs_reader: bool
) -> Tuple[Optional[LowFormat], str]:
    """``resolve_low_format`` without its start-up error: ``(format, "")`` or ``(None, why not)``.

    A name the model does not declare stays an error: it is a spelling the user must fix.
    """
    declared = {candidate.name: candidate for candidate in model.low_formats}
    low_levels = [GPU_LO] if needs_reader else [level_name(Hardware.HOST, Precision.LO)]
    if name != "auto":
        if name not in declared:
            resolve_low_format(name, model, mode=mode, low_levels=low_levels)  # raises
        chosen = declared[name]
        if chosen.unsupported_reason is not None:
            return None, f"low_format {name!r} cannot serve this deployment: {chosen.unsupported_reason}"
        if needs_reader and not chosen.readers:
            return None, f"nothing on the GPU reads the low-precision format {name!r}"
        return chosen, ""
    offered = [
        candidate
        for candidate in model.low_formats
        if not candidate.by_name and (needs_reader or not candidate.auto_needs_gpu_lo)
    ]
    candidates = [candidate for candidate in offered if candidate.unsupported_reason is None]
    if not needs_reader:
        candidates = sorted(candidates, key=lambda candidate: bool(candidate.readers))
    for candidate in candidates:
        if candidate.readers or not needs_reader:
            return candidate, ""
    refused = [
        f"{candidate.name}: {candidate.unsupported_reason}"
        for candidate in offered
        if candidate.unsupported_reason is not None
    ]
    if needs_reader and candidates:
        why = f"{model.manager_name} declares no low-precision KV format that attention can read on the GPU"
    else:
        why = f"{model.manager_name} declares no low-precision KV format for this deployment"
    return None, why + (f" ({'; '.join(refused)})" if refused else "")


def effective_settings(
    settings: LevelMixSettings, model: ModelDeclaration, gpu_lo_reasons: Sequence[str] = ()
) -> EffectiveLevelMix:
    """Rewrite the user's settings to the nearest mode the model family supports.

    Args:
        settings: The user's ``level_mix`` settings.
        model: The low-precision formats the family's cache manager declares for this deployment.
        gpu_lo_reasons: Why this deployment cannot read a low-precision GPU level; empty when it can.

    Raises:
        ValueError: The settings do not agree with their mode, or ``low_format`` names a format
            the model does not declare.
    """
    resolve_settings(settings)  # the settings must agree with their mode
    requested = settings.mode
    if requested == "offload":
        return EffectiveLevelMix(requested, "offload", None, None)
    reasons: List[str] = []
    mode = requested
    if MODE_PRESETS[requested].gpu_lo > 0:
        problems = list(gpu_lo_reasons)
        chosen, why = _choose_low_format(settings.low_format, model, mode=requested, needs_reader=True)
        if chosen is None and not problems:
            problems.append(why)
        if not problems:
            return EffectiveLevelMix(requested, requested, settings, chosen.name)
        reasons.append("a low-precision GPU level cannot be read here: " + "; ".join(problems))
        if requested == "no_requant_cold_page":
            mode = "cold_page"
        else:
            # What the policy keeps in high precision must not be stored in low precision, and the
            # native level table has one successor per level: every level below the GPU is high.
            return EffectiveLevelMix(requested, "offload", None, None, tuple(reasons))
    # mode is cold_page: the low-precision levels are host and disk.
    chosen, why = _choose_low_format(settings.low_format, model, mode=mode, needs_reader=False)
    if chosen is None:
        reasons.append("no low-precision host / disk level: " + why)
        return EffectiveLevelMix(requested, "offload", None, None, tuple(reasons))
    if mode == requested:
        return EffectiveLevelMix(requested, mode, settings, chosen.name)
    # no_requant_cold_page without its gpu.lo: the cold_page layout; a route the user wrote for or
    # through gpu.lo names a level that is not built.
    routes = {
        src: tuple(name for name in order if name != GPU_LO)
        for src, order in settings.pressure_order.items()
        if src != GPU_LO
    }
    narrowed = LevelMixSettings(
        mode=mode,
        low_format=settings.low_format,
        pressure_order={src: order for src, order in routes.items() if order},
        deny=tuple(pair for pair in settings.deny if GPU_LO not in pair),
        hot_pressure=settings.hot_pressure,
        transitions=settings.transitions,  # a pair that names a level that is not built is dropped
        policy_cells=settings.policy_cells,
        # The method's own shares for the hardware below the GPU; its gpu.lo is not built here.
        default_lo_fraction={
            hardware: value
            for hardware, value in settings.default_lo_fraction.items()
            if Hardware(hardware) is not HARDWARE_ORDER[0]
        },
        method=settings.method,
    )
    return EffectiveLevelMix(requested, mode, narrowed, chosen.name, tuple(reasons))


# --------------------------------------------------------------------------------------------
# Output: the plan
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LevelSpec:
    name: str
    hardware: Hardware
    precision: Precision
    quota: int  # bytes, greater than 0
    readable: bool  # attention reads pages of this level in place


@dataclass(frozen=True)
class LevelPlan:
    """The levels that are built and how pages move between them. Read-only.

    Levels are addressed by cache-level index (the position in ``levels``) or by name.
    """

    mode: str
    levels: Tuple[LevelSpec, ...]
    # Direct-transfer matrix, [from][to]: the conversion of that hop, None = not allowed.
    transfers: Tuple[Tuple[Optional[Conversion], ...], ...]
    # Per level: where its pages go when it is full, in the order tried. () = they are dropped.
    pressure_order: Tuple[Tuple[int, ...], ...]
    # Per level: the GPU level a request reads its pages from (the level itself if readable).
    resume: Tuple[int, ...]
    hot_pressure: HotPressure
    # The entries of pressure_order the user wrote, as (level, order) pairs in level order; the
    # others were generated. Pairs, not a dict: the plan cannot be changed and can be hashed.
    pressure_overrides: Tuple[Tuple[int, Tuple[int, ...]], ...]
    deny: FrozenSet[Tuple[int, int]]
    policy: str
    low_format: Optional[str]  # None when no low-precision level is built
    converted_life_cycles: Tuple[str, ...]
    # The transition matrix (level_mix_matrix.TransitionMatrix): for every ordered pair of levels who may
    # take it (memory pressure, an algorithm, a request's return, nobody) and what the hop does. It is
    # what the native manager is made to follow; where it differs from ``pressure_order`` (which lists
    # every level a page could fall to), the matrix is what happens.
    matrix: Optional[object] = None
    # Per built hardware: (hardware, low-precision share, where the share comes from: "given" = the user
    # pinned it in kv_cache_config.level_mix, or "default of <method>").
    shares: Tuple[Tuple[str, float, str], ...] = ()

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(spec.name for spec in self.levels)

    def share_rows(self) -> List[dict]:
        """One row per built level: its share of its hardware's KV budget, and whether that share was given
        or is the method's default (for the start-up log and the start-up record)."""
        by_hardware = {hardware: (share, source) for hardware, share, source in self.shares}
        rows = []
        for spec in self.levels:
            if spec.hardware.value not in by_hardware:
                continue
            low, source = by_hardware[spec.hardware.value]
            rows.append(
                {
                    "level": spec.name,
                    "share": round(low if spec.precision is Precision.LO else 1.0 - low, 6),
                    "of": spec.hardware.value,
                    "source": source,
                    "bytes": int(spec.quota),
                }
            )
        return rows

    def describe_shares(self) -> List[str]:
        """The rows of ``share_rows`` in plain words, one line per level."""
        return [
            f"{row['level']} {row['share']:.2f} of the {row['of']} KV budget "
            f"({row['bytes'] / (1 << 30):.2f} GiB): {row['source']}"
            for row in self.share_rows()
        ]

    def index(self, name: str) -> Optional[int]:
        """Cache-level index of a level name; None when that level is not built."""
        for level, spec in enumerate(self.levels):
            if spec.name == name:
                return level
        return None

    def has(self, name: str) -> bool:
        return self.index(name) is not None

    def spec(self, level: Union[int, str]) -> LevelSpec:
        return self.levels[self._level(level)]

    def conversion(self, src: Union[int, str], dst: Union[int, str]) -> Optional[Conversion]:
        return self.transfers[self._level(src)][self._level(dst)]

    def allowed(self, src: Union[int, str], dst: Union[int, str]) -> bool:
        return self.conversion(src, dst) is not None

    def allowed_transfers(self) -> List[Tuple[str, str, Conversion]]:
        """Every allowed direct transfer as (from, to, conversion), in level order."""
        names = self.names
        return [
            (names[src], names[dst], conversion)
            for src, row in enumerate(self.transfers)
            for dst, conversion in enumerate(row)
            if conversion is not None
        ]

    def resume_target(self, level: Union[int, str]) -> int:
        return self.resume[self._level(level)]

    def onboard_level(self, precision: Precision) -> int:
        """GPU level a page of this precision returns to: gpu.lo for low precision if built.

        ``resume`` holds the same answer per level, and differs only where ``deny`` forbids it.
        """
        for level in self.gpu_levels:
            if self.levels[level].precision is precision:
                return level
        return 0

    @property
    def gpu_levels(self) -> Tuple[int, ...]:
        """The levels attention reads in place; always a prefix of the level list."""
        return tuple(level for level, spec in enumerate(self.levels) if spec.readable)

    def group(self, hardware: Hardware) -> Tuple[int, ...]:
        """The levels of one hardware tier (its level group), high precision first."""
        return tuple(level for level, spec in enumerate(self.levels) if spec.hardware is hardware)

    @property
    def uses_level_table(self) -> bool:
        """Whether a low-precision level is built, so the native manager needs the precisions."""
        return any(spec.precision is Precision.LO for spec in self.levels)

    @property
    def is_main_cascade(self) -> bool:
        """True when the plan is what main does without level mix: nothing is handed over.

        Every level is high precision, pages of a full level fall through all deeper levels in
        order, and no transfer is denied.
        """
        count = len(self.levels)
        cascade = tuple(tuple(range(level + 1, count)) for level in range(count))
        return not self.uses_level_table and not self.deny and self.pressure_order == cascade

    @property
    def gpu_hi_can_evict(self) -> bool:
        """Whether a full gpu.hi can push pages to another level (suspending a request helps)."""
        return bool(self.pressure_order[0])

    def describe(self) -> str:
        """One line per level, for the start-up log."""
        lines = []
        for level, spec in enumerate(self.levels):
            # Where the pages really go: the pressure chain of the transition matrix.
            chain = self.matrix.pressure_chain(level) if self.matrix is not None else self.pressure_order[level]
            order = [self.levels[dst].name for dst in chain] + [DROP]
            back = (
                "read in place"
                if spec.readable
                else f"returns to {self.levels[self.resume[level]].name}"
            )
            lines.append(
                f"L{level} {spec.name} {spec.quota / (1 << 30):.2f} GiB; "
                f"when full: {' -> '.join(order)}; {back}"
            )
        return "\n".join(lines)

    def _level(self, level: Union[int, str]) -> int:
        if isinstance(level, str):
            found = self.index(level)
            if found is None:
                raise KeyError(
                    f"cache level {level!r} is not built; built levels: {list(self.names)}"
                )
            return found
        return int(level)


def split_group_quota(total: int, lo_fraction: float) -> Tuple[int, int]:
    """Split the bytes of one hardware into (high-precision bytes, low-precision bytes)."""
    lo = min(total, max(0, round(total * lo_fraction)))
    return total - lo, lo


def build_level_plan(
    settings: LevelMixSettings,
    *,
    group_quota: Mapping[Union[Hardware, str], int],
    model: Optional[ModelDeclaration] = None,
) -> LevelPlan:
    """Build the plan, or raise the start-up error.

    Args:
        settings: The user's ``level_mix`` settings.
        group_quota: Bytes of each hardware tier as the manager sized it without level mix. A
            missing or zero entry means that hardware is not configured.
        model: What the model's cache manager declares; needed once a low-precision level is built.
    """
    resolved = resolve_settings(settings)
    model = model if model is not None else ModelDeclaration()
    levels = _build_levels(resolved.lo_fraction, group_quota)
    count = len(levels)
    index = {spec.name: level for level, spec in enumerate(levels)}
    if MODE_PRESETS[settings.mode].gpu_lo > 0 and GPU_LO not in index:
        # resolve_settings refused a share of 0. This is a share that rounds to no bytes: the
        # mode is built around gpu.lo, so a plan of another shape must not come back silently.
        raise ValueError(
            f"kv_cache_config.level_mix.mode={settings.mode!r} needs a gpu.lo level, but "
            f"gpu_lo_fraction={resolved.lo_fraction[HARDWARE_ORDER[0]]:g} of the GPU cache size "
            f"({levels[0].quota} bytes) rounds to 0 bytes; raise gpu_lo_fraction."
        )

    low_format, converted = None, ()
    low_levels = [spec.name for spec in levels if spec.precision is Precision.LO]
    if low_levels:
        low_format = resolve_low_format(
            settings.low_format, model, mode=settings.mode, low_levels=low_levels
        ).name
        converted = converted_life_cycles(model, low_format, gpu_lo_built=GPU_LO in index)

    # A level that is not built is skipped everywhere: in the matrix, in deny, in the routes.
    deny = frozenset(
        (index[src], index[dst]) for src, dst in settings.deny if src in index and dst in index
    )
    static = [[_conversion(src, dst, levels) for dst in range(count)] for src in range(count)]
    transfers = tuple(
        tuple(None if (src, dst) in deny else static[src][dst] for dst in range(count))
        for src in range(count)
    )

    orders: List[Tuple[int, ...]] = []
    overrides: List[Tuple[int, Tuple[int, ...]]] = []
    for src, spec in enumerate(levels):
        user = settings.pressure_order.get(spec.name)
        if user is not None:
            order = _user_pressure_order(src, user, levels, index, static, deny)
            overrides.append((src, order))
        else:
            order = None  # the pressure chain of the plan's transition matrix, below
        orders.append(order)

    from .level_mix_matrix import plan_matrix

    matrix = plan_matrix(
        levels,
        hot_pressure=resolved.hot_pressure,
        pressure_overrides=overrides,
        transitions=settings.transitions,
        policy=resolved.policy,
        policy_cells=settings.policy_cells,
        # A layer group whose pages are not converted for the low GPU level is not read there: its pages pass
        # that level by and are locked at level 0 (DeepSeek-V4's sliding-window caches and state).
        unread_life_cycles=GPU_LO in index and len(converted) < len(model.life_cycles),
    )
    # Where the pages of a level fall under memory pressure is ONE thing: the pressure chain of the transition
    # matrix (the base default: the next deeper level of the level's own precision; a method's pressure cell
    # where it defined one). A level the user wrote a pressure_order for keeps what the user wrote.
    for src, spec in enumerate(levels):
        if orders[src] is not None:
            continue
        chain = tuple(int(level) for level in matrix.pressure_chain(src))
        # A denied hop leaves the order (the plan's own, older rule list; the configuration has no deny).
        order = tuple(dst for dst in chain if (src, dst) not in deny)
        if chain and not order:
            raise ValueError(
                "kv_cache_config.level_mix.rules.deny removes every level the pages of "
                f"{spec.name} can go to when it is full; write "
                f"rules.pressure_order[{spec.name!r}] = ['drop'] if they are meant to be "
                "dropped."
            )
        orders[src] = order
    return LevelPlan(
        mode=settings.mode,
        levels=tuple(levels),
        transfers=transfers,
        pressure_order=tuple(orders),
        resume=tuple(_resume_target(level, levels, transfers) for level in range(count)),
        hot_pressure=resolved.hot_pressure,
        pressure_overrides=tuple(overrides),
        deny=deny,
        policy=resolved.policy,
        low_format=low_format,
        converted_life_cycles=converted,
        matrix=matrix,
        shares=tuple(
            (hardware.value, float(resolved.lo_fraction[hardware]), resolved.lo_source.get(hardware, ""))
            for hardware in HARDWARE_ORDER
            if any(spec.hardware is hardware for spec in levels)
        ),
    )


def _build_levels(
    lo_fraction: Mapping[Hardware, float], group_quota: Mapping[Union[Hardware, str], int]
) -> List[LevelSpec]:
    quotas = {Hardware(hardware): int(quota) for hardware, quota in group_quota.items()}
    levels: List[LevelSpec] = []
    for hardware in HARDWARE_ORDER:
        total = quotas.get(hardware, 0)
        if total <= 0:
            continue
        hi, lo = split_group_quota(total, lo_fraction[hardware])
        for precision, quota in ((Precision.HI, hi), (Precision.LO, lo)):
            if quota > 0:  # a level of size 0 is not built
                levels.append(
                    LevelSpec(
                        level_name(hardware, precision),
                        hardware,
                        precision,
                        quota,
                        readable=hardware in READABLE_HARDWARE,
                    )
                )
    if not levels or levels[0].name != GPU_HI:
        raise ValueError(
            "kv_cache_config.level_mix: gpu.hi cannot be empty; new tokens are written there."
        )
    return levels


def _conversion(src: int, dst: int, levels: Sequence[LevelSpec]) -> Optional[Conversion]:
    """The static matrix. Level 0 is gpu.hi, the only level that is not stored as one blob.

    Same rule as the native level table (its ``migrationOp``) and route table
    (``defaultTransferKind``): the three must agree pair by pair.
    """
    if src == dst:
        return None
    if src == 0:
        return Conversion.PACK if levels[dst].precision is Precision.HI else Conversion.ENCODE
    if dst == 0:
        return Conversion.UNPACK if levels[src].precision is Precision.HI else Conversion.DECODE
    if levels[src].precision is levels[dst].precision:
        return Conversion.COPY
    return None  # high blob -> low blob: not in this version; low blob -> high blob: never


def _user_pressure_order(
    src: int,
    user: Sequence[str],
    levels: Sequence[LevelSpec],
    index: Mapping[str, int],
    static: Sequence[Sequence[Optional[Conversion]]],
    deny: FrozenSet[Tuple[int, int]],
) -> Tuple[int, ...]:
    name = levels[src].name
    destinations = []
    for dst_name in user:
        if dst_name == DROP or dst_name not in index:
            continue  # a level that is not built is skipped
        dst = index[dst_name]
        if dst <= src or static[src][dst] is None:
            raise ValueError(
                f"kv_cache_config.level_mix.rules.pressure_order[{name!r}] names {dst_name!r}: "
                "pages under pressure move only to the same or a colder hardware tier, never "
                "from low to high precision, and from high to low precision only out of gpu.hi."
            )
        if (src, dst) not in deny:
            destinations.append(dst)
    if not destinations and DROP not in user:
        raise ValueError(
            f"kv_cache_config.level_mix.rules.pressure_order[{name!r}] = {list(user)} has no "
            f"built level (built: {sorted(index)}); name a built level or add 'drop'."
        )
    if destinations != sorted(destinations):
        in_order = [levels[dst].name for dst in sorted(destinations)]
        raise ValueError(
            f"kv_cache_config.level_mix.rules.pressure_order[{name!r}] = {list(user)}: list the "
            f"levels from warm to cold ({in_order}). A page that is pushed out only falls "
            "downwards, so a level listed after a colder one would never be tried."
        )
    return tuple(destinations)


def _resume_target(
    level: int,
    levels: Sequence[LevelSpec],
    transfers: Sequence[Sequence[Optional[Conversion]]],
) -> int:
    """The GPU level a request reads a page of ``level`` from.

    A readable level: itself. Otherwise the GPU level that takes the page as it is (gpu.lo for a
    low-precision page), else gpu.hi.
    """
    if levels[level].readable:
        return level
    for gpu_level, spec in enumerate(levels):
        if spec.readable and transfers[level][gpu_level] is Conversion.COPY:
            return gpu_level
    if transfers[level][0] is not None:
        return 0
    raise ValueError(
        f"kv_cache_config.level_mix.rules.deny leaves pages in {levels[level].name} with no GPU "
        "level to return to; a request could never use them again."
    )


# --------------------------------------------------------------------------------------------
# Start-up checks that need facts from outside the plan
# --------------------------------------------------------------------------------------------


def check_level_minimums(plan: LevelPlan, minimum_bytes: Mapping[str, int]) -> None:
    """Each level must hold one slot per pool group.

    ``minimum_bytes`` maps a level name to that size. The native manager would otherwise raise a
    too small quota silently, which breaks the split of the hardware's budget.
    """
    for spec in plan.levels:
        needed = int(minimum_bytes.get(spec.name, 0))
        if spec.quota < needed:
            hardware = spec.hardware.value
            raise ValueError(
                f"kv_cache_config.level_mix: level {spec.name} was given {spec.quota} bytes but "
                f"needs at least {needed} bytes for one slot per pool group. Raise the "
                f"{hardware} cache size or change {hardware}_lo_fraction (0 or 1 removes one "
                "of the two levels)."
            )


def check_kv_consumers(plan: LevelPlan, unsupported: Sequence[str]) -> None:
    """With gpu.lo, every module that reads KV must take the page tables of both GPU levels.

    ``unsupported`` names the active ones that do not; the modules that read KV report it.
    """
    if plan.has(GPU_LO) and unsupported:
        raise NotImplementedError(
            "kv_cache_config.level_mix builds a gpu.lo level, but these KV consumers read only "
            f"the page table of level 0: {', '.join(unsupported)}."
        )


@dataclass(frozen=True)
class Deployment:
    """What a manager is started with, as far as a level layout can conflict with it.

    THE place for "which other mechanism of the KV cache manager does a level layout refuse": the manager
    fills this from the values it really receives (``level_mix_wiring.resolve_level_mix``) and asks
    ``check_deployment``. A refusal depends on the three CONDITIONS below and on nothing else (a mode name is
    not a condition); the other fields are the facts of the deployment. The defaults describe a deployment
    that restricts nothing.
    """

    manager_name: str = "KVCacheManagerV2"
    # How the user turned the levels on, for the sentences ("kv_cache_config.level_mix.mode='cold_page'").
    label: str = "kv_cache_config.level_mix"

    # ---- the three conditions ----
    builds_gpu_lo: bool = False  # a low-precision GPU level, read in place, is built
    both_precisions_below_gpu: bool = False  # a hardware below the GPU holds a high AND a low level
    moves_pages: bool = False  # a method moves pages between levels (not only memory pressure)

    # ---- the facts ----
    beam_width: int = 1
    cold_page_window: bool = False  # the cold-page method keeps its first N / last N window (main's option)
    mains_window_layers: bool = False  # a codec provider that adds main's own high-precision window layers
    locality_domains: bool = False
    disaggregated: bool = False
    kv_connector: bool = False
    sparse_kv_offload: bool = False
    context_parallel_size: int = 1
    helix: bool = False  # the context parallelism is HELIX
    reuse_policy: str = "all_reusable"  # block_reuse_config.policy as the manager runs it
    # The reuse policies under which this manager commits what a running request computes.
    committing_reuse_policies: Tuple[str, ...] = ("all_reusable",)
    pool_rebalance: bool = False  # kv_cache_config.enable_kv_pool_rebalance
    remote_level: bool = False  # remote_cache_config.level
    needs_level_below_gpu: bool = False  # the method IS a level below the GPU (the cold-page methods)
    host_level: bool = True  # a host cache is configured (host_cache_size is not 0)
    disk_level: bool = False  # a disk cache is configured


@dataclass(frozen=True)
class DeploymentAnswer:
    """What ``check_deployment`` says: the refusals (each one sentence that says WHAT conflicts; the manager
    does not start) and the warnings (it starts; each is logged once)."""

    refusals: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()


def check_deployment(deployment: Deployment) -> DeploymentAnswer:
    """Which other mechanisms of the KV cache manager conflict with the levels of this deployment.

    Refuse only what really conflicts. Every refusal is tied to one of the three conditions of
    ``Deployment``, or is unconditional because the mechanism is not designed for any level layout yet
    (KV connectors: paused; a remote level, the pool auto-tuner and HELIX: native or codec work). What is NOT
    refused although it once was: beam search and locality domains without a low GPU level, pipeline
    parallelism, the reuse policies that commit only the prompt (a warning), the disk prefetch (one prefetch
    per host level), a disk without a host, and disaggregated serving: a request is handed to the other
    server level by level (a page of gpu.lo into the peer's gpu.lo, as it is; tensorrt_llm/_torch/
    disaggregation/resource/levels.py). What disaggregated serving cannot do with a low GPU level is
    refused where it is known: two servers that are not aligned at their first contact, pipelined transfer
    when the transceiver starts, generation-first scheduling when such a request arrives.
    """
    d = deployment
    refusals: List[str] = []
    warnings: List[str] = []

    # ---- condition 1: a low-precision GPU level is built ----
    if d.beam_width > 1 and d.builds_gpu_lo:
        refusals.append(
            f"beam search (max_beam_width={d.beam_width}) with a low-precision GPU level: the readers of "
            "that level build one two-level page table per request, not one per beam"
        )
    elif d.beam_width > 1 and d.cold_page_window:
        refusals.append(
            f"beam search (max_beam_width={d.beam_width}) with the cold-page first / last N window: the kept "
            "head and tail are followed per request, not per beam (main refuses its own window with beams too)"
        )
    if d.locality_domains and d.builds_gpu_lo:
        refusals.append(
            "locality domains with a low-precision GPU level: the native manager splits only the hot GPU "
            "tier into locality domains, so a GPU level below level 0 would sit in one domain"
        )

    # ---- condition 2: both precisions below the GPU ----
    # Nothing is refused by it today. (The disk prefetch, kv_cache_config.disk_prefetch_num_reqs, was: it named
    # one host level. The manager now prefetches once per host level, along the cells the matrix defines.)

    # ---- condition 3: a method moves pages ----
    if d.moves_pages and d.reuse_policy not in d.committing_reuse_policies:
        warnings.append(
            f"block_reuse_config.policy={d.reuse_policy!r} with {d.label}: this policy commits a request's "
            "prompt, not what it generates, and a method moves committed blocks only; so the prompt's blocks "
            "move and the generated blocks stay in gpu.hi until the request ends"
        )

    # ---- every level layout (not designed, or native / codec work) ----
    if d.mains_window_layers:
        refusals.append(
            "kv_cache_compression_config.mixed_precision_first_n / last_n (the cold-page first / last N "
            "window of main): it adds high-precision layers of its own, which the levels do not know"
        )
    if d.kv_connector:
        refusals.append(
            "a KV connector: how a page of a low-precision level is exported to and imported from a connector "
            "is not designed (paused)"
        )
    if d.sparse_kv_offload:
        refusals.append(
            "sparse KV cache offload: the codec of the low-precision levels does not take the sparse layout "
            "of an offloaded history, and the offload resizes cache level 1 as its host level"
        )
    if d.helix or d.context_parallel_size > 1:
        name = "HELIX context parallelism" if d.helix else f"context parallelism (cp_size={d.context_parallel_size})"
        refusals.append(
            f"{name}: no codec of the low-precision levels is built for a context-parallel rank, which holds "
            "one part of every request's history"
        )
    if d.pool_rebalance:
        refusals.append(
            "kv_cache_config.enable_kv_pool_rebalance: the pool auto-tuner is off in a manager whose levels "
            "have precisions"
        )
    if d.remote_level:
        refusals.append(
            "a remote cache level (remote_cache_config.level): the level list has no remote group"
        )
    if d.needs_level_below_gpu and not d.host_level and not d.disk_level:
        refusals.append(
            f"{d.label} needs a host cache level or a disk cache level below the GPU (the method stores "
            "what leaves the GPU there), but kv_cache_config.host_cache_size is 0 and no disk cache is "
            "configured"
        )
    return DeploymentAnswer(tuple(refusals), tuple(warnings))
