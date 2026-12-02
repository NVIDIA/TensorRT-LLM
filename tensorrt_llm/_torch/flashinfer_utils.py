# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import importlib
import os
import platform
import threading
import time
import traceback
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ..logger import logger

IS_FLASHINFER_AVAILABLE = False


def get_env_enable_pdl() -> bool:
    enabled = os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"
    if enabled and not getattr(get_env_enable_pdl, "_printed", False):
        logger.info("PDL enabled")
        setattr(get_env_enable_pdl, "_printed", True)
    return enabled


if platform.system() != "Windows":
    try:
        import flashinfer
        logger.info(f"flashinfer is available: {flashinfer.__version__}")
        IS_FLASHINFER_AVAILABLE = True
    except ImportError:
        traceback.print_exc()
        print(
            "flashinfer is not installed properly, please try pip install or building from source codes"
        )

if IS_FLASHINFER_AVAILABLE:
    from .flashinfer_cubin_pool import install_shared_cubin_pool

    install_shared_cubin_pool()

# The FlashInfer JIT modules a model can have built while its checkpoint loads
# (``DecoderModelForCausalLM.flashinfer_modules_to_prebuild``): for each name,
# the FlashInfer module and the function in it that describes the JIT module.
# FlashInfer's own call sites build and load the same description on first use.
PREBUILDABLE_FLASHINFER_MODULES: Dict[str, Tuple[str, str]] = {
    "sampling": ("flashinfer.jit.sampling", "gen_sampling_module"),
    "trtllm_gen_fmha": ("flashinfer.jit", "gen_trtllm_gen_fmha_module"),
    "rope": ("flashinfer.jit.rope", "gen_rope_module"),
    "page": ("flashinfer.jit.page", "gen_page_module"),
    "trtllm_utils": ("flashinfer.jit.tllm_utils", "gen_trtllm_utils_module"),
    "mxfp8_gemm_cutlass":
    ("flashinfer.jit.gemm.core", "gen_gemm_sm100_module_cutlass_mxfp8"),
}

_PREBUILD_THREAD_PREFIX = "flashinfer-prebuild-"


class FlashInferModulePrebuild:
    """Builds FlashInfer JIT modules on background threads, one per module.

    A thread builds its module without loading it, under the file lock that
    FlashInfer's ``build_and_load`` takes, so the first call that needs the
    module waits for a build still running and then loads the result. The
    compiles run in ninja and nvcc subprocesses. A module with an AOT or an
    already built library is skipped. A build that fails is left to the
    module's first use, which builds it or raises as it does without this.
    """

    def __init__(self, names: Iterable[str]) -> None:
        self._device = _current_cuda_device()
        # Seconds per built module; None for a module that needed no build.
        self._built: Dict[str, Optional[float]] = {}
        self._failed: Dict[str, Exception] = {}
        self._threads: List[threading.Thread] = []
        for name in dict.fromkeys(names):
            gen_spec = _module_description(name)
            if gen_spec is None:
                continue
            thread = threading.Thread(target=self._build,
                                      args=(name, gen_spec),
                                      name=_PREBUILD_THREAD_PREFIX + name,
                                      daemon=True)
            thread.start()
            self._threads.append(thread)

    @property
    def modules(self) -> Tuple[str, ...]:
        """The modules whose builds started."""
        return tuple(thread.name[len(_PREBUILD_THREAD_PREFIX):]
                     for thread in self._threads)

    def _build(self, name: str, gen_spec: Callable[[], Any]) -> None:
        try:
            if self._device is not None:
                import torch

                # Anything FlashInfer runs on the device uses this rank's.
                torch.cuda.set_device(self._device)
            spec = gen_spec()
            if spec.is_aot or spec.is_compiled:
                self._built[name] = None
                return
            start = time.perf_counter()
            spec.build(need_lock=True)
            self._built[name] = time.perf_counter() - start
        # Best effort: the module's first use builds it again or raises there.
        except Exception as e:  # noqa: BLE001
            self._failed[name] = e

    def join(self) -> None:
        """Wait for the builds, then log what they built and what failed."""
        start = time.perf_counter()
        for thread in self._threads:
            thread.join()
        waited = time.perf_counter() - start
        built = ", ".join(f"{name} {seconds:.1f}s"
                          for name, seconds in self._built.items()
                          if seconds is not None)
        present = ", ".join(name for name, seconds in self._built.items()
                            if seconds is None)
        logger.info("FlashInfer JIT modules built while the checkpoint loaded: "
                    f"{built or 'none'}" +
                    (f"; already built: {present}" if present else "") +
                    f"; waited {waited:.1f}s for them")
        for name, e in self._failed.items():
            logger.warning(
                f"Building FlashInfer's {name} JIT module while the checkpoint "
                f"loaded failed; its first use builds it. "
                f"{type(e).__name__}: {e}")


def start_flashinfer_module_builds(
        names: Iterable[str]) -> Optional[FlashInferModulePrebuild]:
    """Start building the FlashInfer JIT modules ``names`` (keys of
    ``PREBUILDABLE_FLASHINFER_MODULES``) on background threads.

    None when nothing starts: no names, no FlashInfer, its JIT turned off
    (``FLASHINFER_DISABLE_JIT``), or none of the names describes a module.
    """
    names = tuple(names)
    if (not names or not IS_FLASHINFER_AVAILABLE
            or os.environ.get("FLASHINFER_DISABLE_JIT")):
        return None
    prebuild = FlashInferModulePrebuild(names)
    if not prebuild.modules:
        return None
    logger.info(f"Building FlashInfer JIT modules {', '.join(prebuild.modules)}"
                " while the checkpoint loads")
    return prebuild


def _module_description(name: str) -> Optional[Callable[[], Any]]:
    """The FlashInfer function that describes the JIT module ``name``; None,
    with a warning, for an unknown name or a function this FlashInfer lacks."""
    if name not in PREBUILDABLE_FLASHINFER_MODULES:
        logger.warning(
            f"No FlashInfer JIT module {name!r} to build while the checkpoint "
            f"loads; known: {', '.join(sorted(PREBUILDABLE_FLASHINFER_MODULES))}"
        )
        return None
    module, function = PREBUILDABLE_FLASHINFER_MODULES[name]
    try:
        return getattr(importlib.import_module(module), function)
    except (ImportError, AttributeError) as e:
        logger.warning(
            f"FlashInfer's {name} JIT module is not described where expected "
            f"({module}.{function}); its first use builds it. "
            f"{type(e).__name__}: {e}")
        return None


def _current_cuda_device() -> Optional[int]:
    import torch

    return torch.cuda.current_device() if torch.cuda.is_available() else None
