# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: the level method each OLD configuration of main runs as.

Two configurations of main lower the precision of KV pages, and both are spelled exactly as before:

- ``kv_cache_config.dtype: mixed_nvfp4_<high>`` with ``mixed_precision_first_n`` / ``mixed_precision_last_n``
  (main's mixed-precision KV) runs as the SINGLE-COPY first N / last N method: ``gpu.hi`` in ``<high>`` and
  ``gpu.lo`` (each precision on its own chain below the GPU), ``FirstLastNPolicy`` with the window of the old
  fields. Every block exists once; a block that leaves the window is moved to ``gpu.lo`` by the algorithm
  between two steps. Nothing of main's two-pool machinery runs.
- ``kv_cache_compression_config: {algorithm: quantization_for_cold_page}`` (main's cold-page compression) runs
  as the cold-page method: ``gpu.hi`` + ``host.lo`` (+ ``disk.lo``), and ``host.hi`` (+ ``disk.hi``) for the
  pages its first N / last N window keeps. The codec is the object main's own factory builds from the user's
  options (its format, ``quant``: NVFP4 or TurboQuant, included), on every model family, so the bytes that leave
  the GPU are main's.

Nothing configured stays traditional offloading: no method object, main's cache tiers.

WHERE IT IS DECIDED. Before any manager exists: ``route`` reads the arguments and the model configuration and
answers either "the level path" (with the configuration of the method) or "main's own code", with the reasons.
The model loader asks it for the KV type the model is built with, the executor's builder (``KvCacheCreator``)
for the method object it hands to the managers. A manager never decides: one that is handed the method object
(marked with ``mark``) runs the level path, one that is not builds what main builds. So main's own tests, which
build managers directly, are main's code.

WHEN MAIN'S OWN CODE IS KEPT (each said once in the log, never as an error): what the level path does not
serve yet. An old configuration never gets a new refusal. The mechanisms a level layout conflicts with are
asked of ``levels/table.py``, ``check_deployment`` (disaggregated serving is not one of them: the two servers
hand the levels over, and refuse where they are not aligned when they meet); the rest is listed in
``mixed_dtype_reasons`` and ``cold_page_reasons``. A Modeling V2 target brings attention code of its own: it takes
the level path when the KV cache manager class its model class names for the cache levels says, in its own body,
through which reader that code reads a low-precision GPU level (``modeling_v2_reader``), and keeps main's code
otherwise.

This module imports nothing of the package at load time.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import LevelLayout

#: The attribute ``mark`` writes on a method object: the old configuration it was built from.
MARK = "old_configuration"

MIXED_DTYPE = "mixed_dtype"
COLD_PAGE = "cold_page"
#: Main's algorithm name of cold-page compression.
COLD_PAGE_ALGORITHM = "quantization_for_cold_page"
#: The option of main's cold-page compression that keeps quantized pages on the GPU (the cold page without
#: re-quantization): its levels are gpu.hi, gpu.lo, host.lo (and disk.lo).
COLD_PAGE_V2_OPTION = "cold_page_v2"
#: The sparse attention families whose model is built with another KV type under main's mixed dtype (their own
#: pool holds the low format), so the route must be known before the model is loaded.
SPARSE_FAMILIES = ("dsa", "deepseek_v4")
#: The attribute of a Modeling V2 target's model class that names the KV cache manager class the cache levels run
#: on for the model's own KV cache (``levels.manager.level_path_manager_cls`` takes it).
MODELING_V2_MANAGER = "cache_levels_kv_cache_manager_cls"
#: What that manager class says in its OWN body (not inherited: a subclass can bring attention code of its own)
#: when the target's model-private attention code reads a low-precision GPU level: the kind of the reader it reads
#: through (``levels.read.base``), "staging" (its attention ops run inside main's mixed-precision staging context)
#: or "gather" (its sparse attention takes the rows the family's gather reader prepares after top-k). The manager's
#: own decision (``levels.manager.effective_cache_levels``) reads the same attribute of the class it is built as.
MODELING_V2_READER = "cache_levels_modeling_v2_reader"
MODELING_V2_READERS = ("staging", "gather")


@dataclass(frozen=True)
class OldConfigRoute:
    """How one old configuration runs.

    ``reasons`` empty: the level path, as the method ``method_config`` names (for cold page: main's own
    configuration object, whose options build main's codec). Not empty: main's own code, and why.
    """

    kind: str  # MIXED_DTYPE or COLD_PAGE
    configuration: str  # what the user wrote, for messages
    method_config: Optional[object] = None
    reasons: Tuple[str, ...] = ()
    # Whether the model was (or will be) built for the level path: the sparse families take another KV type
    # under main's mixed dtype, so for them the answer of the loader cannot be changed afterwards.
    decided_at_load: bool = False

    @property
    def level_path(self) -> bool:
        return not self.reasons

    def describe(self) -> str:
        if self.level_path:
            return f"{self.configuration} runs as a level method ({self.method_name})"
        return f"{self.configuration} keeps main's own code path: " + "; ".join(self.reasons)

    @property
    def method_name(self) -> str:
        if self.kind == MIXED_DTYPE:
            config = self.method_config
            return f"first_last_n, first {getattr(config, 'first_n', '?')}, last {getattr(config, 'last_n', '?')}"
        return "cold page offloading"


# ---- what the configuration says -----------------------------------------------------------------------------------


def _mixed(kv_cache_config: Optional[object]) -> Optional[object]:
    return getattr(kv_cache_config, "mixed_precision_kv", None)


def _is_cold_page(compression_config: Optional[object]) -> bool:
    return (
        compression_config is not None
        and not getattr(type(compression_config), "is_level_method", False)
        and getattr(compression_config, "algorithm", None) == COLD_PAGE_ALGORITHM
    )


def _cache_levels_written(kv_cache_config: Optional[object]) -> Optional[object]:
    return getattr(kv_cache_config, "cache_levels", None)


def _sparse_algorithm(llm_args: object, model_config: Optional[object]) -> Optional[str]:
    sparse = getattr(model_config, "sparse_attention_config", None)
    if sparse is None:
        sparse = getattr(llm_args, "sparse_attention_config", None)
    return getattr(sparse, "algorithm", None)


def modeling_v2_reader(target: Optional[object]) -> Optional[str]:
    """The reader through which the model-private attention code of the Modeling V2 target ``target`` (the model
    class routing selected, ``ModelConfig.modeling_v2_target``) reads a low-precision GPU level: what the KV cache
    manager class its model class names for the cache levels (``MODELING_V2_MANAGER``) says in its own body
    (``MODELING_V2_READER``). None when the model class names no class or the class says no known reader."""
    manager_cls = getattr(target, MODELING_V2_MANAGER, None)
    if not isinstance(manager_cls, type):
        return None
    reader = vars(manager_cls).get(MODELING_V2_READER)
    return reader if reader in MODELING_V2_READERS else None


def _deployment_reasons(
    llm_args: object,
    model_config: Optional[object],
    *,
    configuration: str,
    low_gpu_level: bool,
    cold_page_window: bool = False,
) -> list:
    """What the level path does not serve yet, whatever the old configuration (``low_gpu_level``: the method
    builds gpu.lo and moves pages there; else it is the cold-page method).

    The mechanisms of the KV cache manager a level layout conflicts with are asked of the ONE place that
    knows them, ``levels.table.check_deployment`` (what ``levels.manager.resolve_cache_levels`` refuses for a
    layout the user writes), with the facts the arguments give before a manager exists. An old configuration
    keeps main's own code where that function refuses, and also where it only warns (an old configuration
    gets no new warning either). On top: what is not a conflict of mechanisms but decides who runs.
    """
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import Deployment, check_deployment

    kv = getattr(llm_args, "kv_cache_config", None)
    reasons = []
    target = getattr(model_config, "modeling_v2_target", None)
    if target is not None and modeling_v2_reader(target) is None:
        reasons.append(
            f"a Modeling V2 target was selected for this model ({getattr(target, '__name__', target)}): the "
            "cache levels are not wired into its model-private attention code (the KV cache manager class its "
            f"model class names for them, {MODELING_V2_MANAGER}, says no {MODELING_V2_READER} in its own body)"
        )
    if getattr(kv, "use_kv_cache_manager_v2", True) is not True:
        reasons.append("the V1 KV cache manager has no cache levels")
    written = _cache_levels_written(kv)
    if written is not None and getattr(written, "mode", None) is not None:
        reasons.append(
            f"kv_cache_config.cache_levels.mode={getattr(written, 'mode', None)!r} is written: the levels are then "
            "the ones that spelling asks for"
        )
    remote = getattr(kv, "remote_cache_config", None)
    sparse = getattr(llm_args, "sparse_attention_config", None)
    reuse = getattr(getattr(kv, "block_reuse_config", None), "policy", "all_reusable")
    answer = check_deployment(
        Deployment(
            label=configuration,
            builds_gpu_lo=low_gpu_level,
            moves_pages=low_gpu_level,
            beam_width=int(getattr(llm_args, "max_beam_width", 1) or 1),
            cold_page_window=cold_page_window,
            locality_domains=bool(getattr(llm_args, "enable_locality_domains", False)),
            kv_connector=getattr(llm_args, "kv_connector_config", None) is not None,
            sparse_kv_offload=bool(getattr(sparse, "enable_kv_cache_offload", False)),
            context_parallel_size=int(getattr(llm_args, "context_parallel_size", 1) or 1),
            reuse_policy=str(getattr(reuse, "value", reuse)),
            pool_rebalance=bool(getattr(kv, "enable_kv_pool_rebalance", False)),
            remote_level=remote is not None and getattr(remote, "level", None) is not None,
            needs_level_below_gpu=not low_gpu_level,
            host_level=getattr(kv, "host_cache_size", None) != 0,
            disk_level=bool(getattr(kv, "disk_cache_size", None)),
        )
    )
    reasons.extend(answer.refusals)
    reasons.extend(answer.warnings)
    return reasons


# ---- main's mixed-precision dtype -----------------------------------------------------------------------------------


def mixed_dtype_method_config(kv_cache_config: object) -> Optional[object]:
    """The configuration of the first N / last N method the old dtype runs as: the window of the old fields.
    None without the old dtype."""
    mixed = _mixed(kv_cache_config)
    if mixed is None:
        return None
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import FirstLastNLevelConfig

    return FirstLastNLevelConfig(first_n=int(mixed.first_n), last_n=int(mixed.last_n))


def mixed_dtype_reasons(llm_args: object, model_config: Optional[object]) -> list:
    """Why main's mixed dtype keeps main's own code in this deployment (empty: the level path), from what is
    known before the model is loaded."""
    kv = getattr(llm_args, "kv_cache_config", None)
    mixed = _mixed(kv)
    reasons = []
    reasons.extend(
        _deployment_reasons(
            llm_args,
            model_config,
            configuration=f"kv_cache_config.dtype={getattr(kv, 'dtype', None)!r}",
            low_gpu_level=True,
        )
    )
    if not getattr(kv, "enable_block_reuse", True):
        reasons.append(
            "kv_cache_config.enable_block_reuse=False: blocks are never committed, and the method moves "
            "committed blocks only"
        )
    if getattr(kv, "pool_ratio", None) is not None:
        reasons.append(
            "kv_cache_config.pool_ratio is given: it sizes the two pool groups of main's mixed precision; the "
            "method's levels are sized by kv_cache_config.cache_levels"
        )
    if getattr(kv, "mixed_precision_reuse", "default") != "default":
        reasons.append(
            f"kv_cache_config.mixed_precision_reuse={kv.mixed_precision_reuse!r}: a rule about the second "
            "copy of the window, which the single copy does not have"
        )
    algorithm = _sparse_algorithm(llm_args, model_config)
    if algorithm in SPARSE_FAMILIES:
        if mixed is not None and mixed.high != "fp8":
            reasons.append(
                f"the high dtype is {mixed.high}: the low-precision GPU level of the {algorithm} family holds "
                "records of an FP8 level 0"
            )
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.manager import read_path_problems

        reasons.extend(read_path_problems(None, kv, getattr(llm_args, "attn_backend", None)))
    return reasons


# ---- main's cold-page compression -----------------------------------------------------------------------------------


def cold_page_reasons(llm_args: object, model_config: Optional[object]) -> list:
    """Why main's cold-page compression keeps main's own code in this deployment (empty: the level path).

    Its page format (``quant``) is not a reason: the low-precision levels below the GPU hold the pages of main's
    codec for that format, NVFP4 or TurboQuant (``levels.manager.create_default_codec_provider`` builds it with
    main's factory from these options)."""
    kv = getattr(llm_args, "kv_cache_config", None)
    reasons = []
    compression = getattr(llm_args, "kv_cache_compression_config", None)
    reasons.extend(
        _deployment_reasons(
            llm_args,
            model_config,
            configuration=f"kv_cache_compression_config.algorithm={COLD_PAGE_ALGORITHM!r}",
            low_gpu_level=asks_cold_page_v2(compression),
            cold_page_window=getattr(compression, "mixed_precision_high_window", None) is not None,
        )
    )
    cold_page_format = getattr(compression, "quant", "nvfp4")
    quant = getattr(getattr(model_config, "quant_config", None), "kv_cache_quant_algo", None)
    if quant is not None and str(getattr(quant, "value", quant)).upper() == "NVFP4":
        reasons.append(
            "the KV cache is already NVFP4: main passes no codec (traditional offloading)"
            if cold_page_format == "nvfp4"
            else f"the KV cache is NVFP4: main's {cold_page_format!r} cold-page codec takes an FP16, BF16 or "
            "FP8 KV cache only (main's own factory refuses this deployment)"
        )
    if getattr(kv, "host_cache_size", None) == 0 and not any(
        "host_cache_size is 0" in reason for reason in reasons
    ):
        reasons.append(
            "kv_cache_config.host_cache_size is 0: the cold-page method builds its low-precision level in "
            "the host cache (a disk alone is not handled by it yet)"
        )
    return reasons


# ---- the one answer -------------------------------------------------------------------------------------------------


def route(llm_args: object, model_config: Optional[object] = None) -> Optional[OldConfigRoute]:
    """How the old configuration of ``llm_args`` runs; None when the arguments hold none (nothing configured,
    a level method, another compression algorithm).

    Pure: the same arguments and model configuration give the same answer, so the model loader and the
    executor's builder agree. Main's own validation refuses the two old configurations together.
    """
    kv = getattr(llm_args, "kv_cache_config", None)
    compression = getattr(llm_args, "kv_cache_compression_config", None)
    mixed = _mixed(kv)
    if mixed is not None:
        return OldConfigRoute(
            MIXED_DTYPE,
            f"kv_cache_config.dtype={getattr(kv, 'dtype', None)!r}",
            mixed_dtype_method_config(kv),
            tuple(mixed_dtype_reasons(llm_args, model_config)),
            decided_at_load=_sparse_algorithm(llm_args, model_config) in SPARSE_FAMILIES,
        )
    if _is_cold_page(compression):
        return OldConfigRoute(
            COLD_PAGE,
            f"kv_cache_compression_config.algorithm={COLD_PAGE_ALGORITHM!r}",
            compression,
            tuple(cold_page_reasons(llm_args, model_config)),
        )
    return None


def loader_kv_dtype(llm_args: object, model_config: Optional[object]) -> str:
    """``kv_cache_config.dtype`` as the model loader validates and applies it.

    Main's mixed dtype makes the model's KV type the LOW format on the sparse families (their own pool holds
    the history in NVFP4). On the level path the model writes the HIGH type into gpu.hi and the page is
    quantized when it leaves the window, so the loader is given the high type. Every other configuration:
    what the user wrote.
    """
    dtype = getattr(getattr(llm_args, "kv_cache_config", None), "dtype", "auto")
    decided = route(llm_args, model_config)
    if (
        decided is None
        or decided.kind != MIXED_DTYPE
        or not decided.decided_at_load
        or not decided.level_path
    ):
        return dtype
    return str(_mixed(llm_args.kv_cache_config).high)


def with_reasons(decided: OldConfigRoute, reasons: Tuple[str, ...]) -> OldConfigRoute:
    """``decided`` kept on main's own code for ``reasons`` (found after the first answer)."""
    return OldConfigRoute(
        decided.kind,
        decided.configuration,
        decided.method_config,
        tuple(reasons),
        decided.decided_at_load,
    )


# ---- the mark on the method object ----------------------------------------------------------------------------------


def mark(method: object, decided: OldConfigRoute) -> object:
    """Write on the method object which old configuration it was built from (and return it): its kind, and
    the user's own words with the method it runs as, for messages."""
    setattr(method, MARK, decided.kind)
    setattr(
        method,
        MARK + "_text",
        f"{decided.configuration} (as the level method: {decided.method_name})",
    )
    return method


def old_configuration(method: Optional[object]) -> str:
    """The kind of old configuration ``method`` was built from (``mark``); empty for any other object. The
    method object must be a level method (the mark of its CLASS: main's tests hand Mock providers to the
    manager, and a Mock answers every attribute)."""
    if not getattr(type(method), "is_level_method", False):
        return ""
    return str(getattr(method, MARK, "") or "")


def mains_mixed_precision_kv(
    kv_cache_config: Optional[object], method: Optional[object] = None
) -> Optional[object]:
    """``kv_cache_config.mixed_precision_kv`` for MAIN'S two-pool machinery: None when ``method`` is the level
    method the old dtype runs as (the manager was handed it, so nothing of that machinery is built)."""
    mixed = _mixed(kv_cache_config)
    if mixed is not None and old_configuration(method) == MIXED_DTYPE:
        return None
    return mixed


def asks_cold_page_v2(compression: Optional[object]) -> bool:
    """Whether main's cold-page configuration asks for the cold page without re-quantization."""
    return _is_cold_page(compression) and bool(getattr(compression, COLD_PAGE_V2_OPTION, False))


def cold_page_layout(
    kv_cache_config: Optional[object], compression: Optional[object] = None
) -> object:
    """The level layout of main's cold-page compression on the level path, in the spelling the cache-levels code
    reads: mode ``cold_page`` (gpu.hi, host.lo, disk.lo; with the window host.hi and disk.hi as well) and the
    page format ``cold_page_blob`` = main's own codec for the configured ``quant``, on every model family. The
    shares the user wrote in ``kv_cache_config.cache_levels`` (the split of the host and the disk for the window)
    are kept; the result is a new object and is never stored."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import COLD_PAGE_BLOB

    cold_page_v2 = asks_cold_page_v2(compression)
    written = _cache_levels_written(kv_cache_config)
    shares = {}
    if written is not None:
        names = ("gpu_lo_fraction", "host_lo_fraction", "disk_lo_fraction")
        shares = {
            name: getattr(written, name)
            for name in (names if cold_page_v2 else names[1:])
            if getattr(written, name, None) is not None
        }
        if not cold_page_v2 and getattr(written, "gpu_lo_fraction", None):
            raise ValueError(
                f"kv_cache_config.cache_levels.gpu_lo_fraction={written.gpu_lo_fraction:g} is given, but "
                f"kv_cache_compression_config.algorithm={COLD_PAGE_ALGORITHM!r} builds no low-precision GPU "
                "level: what leaves the GPU is quantized. Remove it."
            )
    if cold_page_v2:
        # gpu.lo holds the model family's own records, read in place; memory pressure quantizes a page into it
        # once, and it moves below the GPU and back by plain copies (levels.matrix.method_cells).
        return LevelLayout(mode="no_requant_cold_page", **shares)
    return LevelLayout(mode="cold_page", low_format=COLD_PAGE_BLOB, **shares)


def mains_page_format() -> tuple:
    """Main's cold-page page (written by main's codec for ``kv_cache_compression_config.quant``: NVFP4 or
    TurboQuant) as a low-precision format a model family offers BY NAME next to its own
    (``levels.table.LowFormat``): ``auto`` never takes it, the layout of main's cold-page compression names it.
    Whether main's codec takes the deployment is main's own answer (its factory and ``build_codec_state``
    raise what they raise on main), so no reason is stated here. No kernel reads this page on the GPU: host
    and disk levels only."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.manager import COLD_PAGE_BLOB_PROVIDER
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import COLD_PAGE_BLOB, LowFormat

    return (LowFormat(COLD_PAGE_BLOB, provider=COLD_PAGE_BLOB_PROVIDER, by_name=True),)


def log_once(decided: Optional[OldConfigRoute]) -> None:
    """One line per executor that says how the old configuration runs."""
    if decided is None:
        return
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.switch import first_time
    from tensorrt_llm.logger import logger

    message = f"Cache levels: {decided.describe()}"
    if not decided.level_path:
        message += ". Nothing changes for this configuration."
    if first_time(message):
        logger.info(message)
