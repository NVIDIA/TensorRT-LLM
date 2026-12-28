# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Collect and freeze machine inputs used for MoE selection."""

import os
from contextlib import contextmanager
from enum import Enum
from functools import lru_cache
from typing import Callable, Dict, Optional, Tuple

from tensorrt_llm.logger import logger

from .impl_contract import MoEEnvironment


class MoEDep(str, Enum):
    """Optional dependencies that affect MoE selection."""

    #: ``import flashinfer`` succeeds. Gates the SM120/SM121 NVFP4 decode
    #: backend (``CuteDslB12xFusedMoE``).
    FLASHINFER = "flashinfer"
    #: The bundled DeepGEMM build exposes the ``fp8_fp4_mega_moe`` kernel.
    DEEPGEMM_MEGAMOE = "deepgemm_megamoe"
    #: ``nvidia-cutlass-dsl[cu13]`` is new enough for the MegaMoE CuteDSL ABI.
    MEGAMOE_CUTEDSL_RUNTIME = "megamoe_cutedsl_runtime"
    #: The ``trtllm::cute_dsl_megamoe_nvfp4_*`` custom ops are registered.
    MEGAMOE_CUTEDSL_OP = "megamoe_cutedsl_op"
    #: The installed CuTe DSL exposes the Rubin helpers the SM107 CuteDSL
    #: kernels are written against.
    CUTEDSL_RUBIN = "cutedsl_rubin"
    #: The installed CuTe DSL also ships the ``cutlass.memory`` /
    #: ``cutlass.tensor_utils`` submodules the Rubin MXFP8 fused FC12 kernel
    #: needs; older Rubin builds miscompile its MXFP8 path.
    CUTEDSL_MXFP8_FUSED_FC12_RUBIN = "cutedsl_mxfp8_fused_fc12_rubin"
    #: The installed CuTe DSL ships those submodules and the Blackwell helpers
    #: the SM100/SM103 port of that kernel needs.
    CUTEDSL_MXFP8_FUSED_FC12_BLACKWELL = "cutedsl_mxfp8_fused_fc12_blackwell"
    #: Locality-domain execution is usable here: SM107, driver support, and
    #: ``DISABLE_LOCALITY_DOMAINS`` unset.
    LOCALITY_DOMAIN = "locality_domain"


class MoEEnvFlag(str, Enum):
    """Environment variables that MoE selection is allowed to read."""

    #: Opt-in to folding the shared experts into the routed grouped GEMM.
    #: Collected rather than read from ``os.environ`` because it changes how
    #: many expert slots the GEMM builds: two ranks disagreeing on it would
    #: otherwise share a fingerprint while building differently shaped layers.
    SHARED_EXPERT_FUSION = "TLLM_MOE_ENABLE_SHARED_EXPERT_FUSION"
    #: Opt-in to the SM90 FP8 block-scale leaf that runs decode-sized batches
    #: through Triton FP8-activation kernels
    #: (``TrtllmTritonFp8ActGroupedGemmFp8BlockScalesImpl``). Collected for the
    #: same reason: it decides which leaf every rank builds.
    SM90_TRITON_FP8_DECODE = "TLLM_MOE_ENABLE_SM90_TRITON_FP8_DECODE"
    #: DenseGEMM uses a scalar FC2 scale instead of splitting K at expert boundaries.
    FUSED_FC2_ALPHA = "TRTLLM_MOE_FUSED_FC2_ALPHA"


# Probe details are logged but excluded from the stable fingerprint.
DepProbe = Callable[[], Tuple[bool, str]]


def _probe_flashinfer() -> Tuple[bool, str]:
    try:
        import flashinfer  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - any import failure means absent
        return False, f"import flashinfer failed: {exc}"
    return True, ""


def _probe_deepgemm_megamoe() -> Tuple[bool, str]:
    from .quantization import _import_deep_gemm, _MegaMoEUnavailable

    try:
        _import_deep_gemm()
    except _MegaMoEUnavailable as exc:
        return False, str(exc)
    return True, ""


def _probe_megamoe_cutedsl_runtime() -> Tuple[bool, str]:
    from .mega_moe.mega_moe_cute_dsl import is_megamoe_cute_dsl_runtime_available

    available, reason = is_megamoe_cute_dsl_runtime_available()
    return bool(available), "" if available else str(reason)


def _probe_cutedsl_rubin() -> Tuple[bool, str]:
    from ...cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    if IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        return True, ""
    return False, "installed CuTe DSL lacks Rubin helpers"


def _probe_cutedsl_mxfp8_fused_fc12_rubin() -> Tuple[bool, str]:
    # Import the op module first: it clears the flag if the vendored kernel
    # fails to import with this CuTe DSL build.
    from ...custom_ops import cute_dsl_custom_ops  # noqa: F401
    from ...cute_dsl_utils import IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE

    if IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE:
        return True, ""
    return (
        False,
        "installed CuTe DSL lacks cutlass.memory / cutlass.tensor_utils or another "
        "module the Rubin MXFP8 fused FC12 kernel imports",
    )


def _probe_cutedsl_mxfp8_fused_fc12_blackwell() -> Tuple[bool, str]:
    # As for Rubin: the op module clears the flag if the kernel import fails.
    # Read the module attributes, which that import may update.
    from ... import cute_dsl_utils
    from ...custom_ops import cute_dsl_custom_ops  # noqa: F401

    if cute_dsl_utils.IS_CUTLASS_DSL_MXFP8_FUSED_FC12_BLACKWELL_AVAILABLE:
        return True, ""
    return (
        False,
        cute_dsl_utils.MXFP8_FUSED_FC12_BLACKWELL_UNAVAILABLE_REASON
        or "CuTe DSL (nvidia-cutlass-dsl) is unavailable",
    )


def _probe_locality_domain() -> Tuple[bool, str]:
    from ...locality_domain_utils import is_locality_domain_enabled

    if is_locality_domain_enabled():
        return True, ""
    return False, "locality domain unsupported or disabled on this machine"


def _probe_megamoe_cutedsl_op() -> Tuple[bool, str]:
    # Read the module because registration updates this flag after import.
    from ..custom_ops import cute_dsl_megamoe_custom_op as megamoe_op

    if megamoe_op.IS_MEGAMOE_OP_AVAILABLE:
        return True, ""
    return False, str(megamoe_op.MEGAMOE_OP_UNAVAILABLE_REASON)


_DEP_PROBES: Dict[MoEDep, DepProbe] = {
    MoEDep.FLASHINFER: _probe_flashinfer,
    MoEDep.DEEPGEMM_MEGAMOE: _probe_deepgemm_megamoe,
    MoEDep.MEGAMOE_CUTEDSL_RUNTIME: _probe_megamoe_cutedsl_runtime,
    MoEDep.MEGAMOE_CUTEDSL_OP: _probe_megamoe_cutedsl_op,
    MoEDep.CUTEDSL_RUBIN: _probe_cutedsl_rubin,
    MoEDep.CUTEDSL_MXFP8_FUSED_FC12_RUBIN: _probe_cutedsl_mxfp8_fused_fc12_rubin,
    MoEDep.CUTEDSL_MXFP8_FUSED_FC12_BLACKWELL: _probe_cutedsl_mxfp8_fused_fc12_blackwell,
    MoEDep.LOCALITY_DOMAIN: _probe_locality_domain,
}

# Preserve prior defaults when environment variables are unset.
_ENV_FLAG_DEFAULTS: Dict[MoEEnvFlag, str] = {
    MoEEnvFlag.SHARED_EXPERT_FUSION: "0",
    MoEEnvFlag.SM90_TRITON_FP8_DECODE: "0",
    MoEEnvFlag.FUSED_FC2_ALPHA: "0",
}

#: Removed in 1.4 (TRTLLM-17328); kept only to warn deployments that still
#: export it, since setting it no longer changes which TRTLLM-Gen leaf runs.
_REMOVED_TRTLLM_GEN_USE_FLASHINFER = "TRTLLM_GEN_FUSED_MOE_USE_FLASHINFER"

# Flags outside ``MoEEnvFlag`` that an out-of-tree MoE leaf reads in ``can_implement``
# (``register_optional_env_flag``). Collected only when set, so leaving them unset leaves the
# environment and its fingerprint exactly as they are without them.
_OPTIONAL_ENV_FLAGS: Tuple[str, ...] = ()

_CACHED_ENVIRONMENT: Optional[MoEEnvironment] = None
_OVERRIDE_ENVIRONMENT: Optional[MoEEnvironment] = None


def _warn_on_removed_env_flags() -> None:
    if _REMOVED_TRTLLM_GEN_USE_FLASHINFER in os.environ:
        logger.warning_once(
            f"{_REMOVED_TRTLLM_GEN_USE_FLASHINFER} was removed and has no effect: "
            "TRTLLM-Gen MoE always runs the native TRT-LLM kernels.",
            key=f"removed_env_{_REMOVED_TRTLLM_GEN_USE_FLASHINFER}",
        )


def _run_probe(dep: MoEDep, probe: DepProbe) -> bool:
    try:
        available, detail = probe()
    except Exception as exc:  # noqa: BLE001 - a broken probe means "absent"
        # Treat broken probes as unavailable while keeping the failure visible.
        logger.warning(f"MoE dependency probe {dep.value} raised {type(exc).__name__}: {exc}")
        return False
    if not available:
        logger.debug(f"MoE dependency {dep.value} unavailable: {detail}")
    return available


@lru_cache(maxsize=1)
def _is_oss_cutlass_moe() -> bool:
    """Query the native build mode, preserving the default for older libraries."""
    import torch

    try:
        query = torch.ops.trtllm.is_oss_cutlass_moe
    except AttributeError:
        logger.debug("CUTLASS MoE build-mode query is unavailable; assuming OSS kernels")
        return True
    return bool(query())


# MV2-EXCEPTION(modelcore): register_optional_env_flag - the family MegaMoE local impl registers its disable switch
# (TRTLLM_M31_DISABLE_MEGAMOE_LOCAL), which its can_implement reads, so the shared MoE resolution's environment collects
# it; the resolution reads only the flags it collects.
def register_optional_env_flag(name: str) -> None:
    """Collect the environment variable ``name`` into the MoE environment whenever it is set.

    For a leaf registered from outside this package whose ``can_implement`` reads a switch of its
    own from ``MoEDeployment.env.env_flags``. Drops the cached environment so the next collection
    sees the flag. Idempotent.
    """
    global _OPTIONAL_ENV_FLAGS, _CACHED_ENVIRONMENT
    if name in _OPTIONAL_ENV_FLAGS or any(flag.value == name for flag in MoEEnvFlag):
        return
    _OPTIONAL_ENV_FLAGS = _OPTIONAL_ENV_FLAGS + (name,)
    _CACHED_ENVIRONMENT = None


def collect_moe_environment(force: bool = False) -> MoEEnvironment:
    """Collect and cache the frozen MoE selection environment."""
    global _CACHED_ENVIRONMENT
    if _OVERRIDE_ENVIRONMENT is not None:
        return _OVERRIDE_ENVIRONMENT
    if _CACHED_ENVIRONMENT is not None and not force:
        return _CACHED_ENVIRONMENT

    from tensorrt_llm._utils import get_sm_version

    _warn_on_removed_env_flags()
    available = tuple(
        sorted(dep.value for dep, probe in _DEP_PROBES.items() if _run_probe(dep, probe))
    )
    env_flags = tuple(
        sorted(
            [
                (flag.value, os.environ.get(flag.value, default))
                for flag, default in _ENV_FLAG_DEFAULTS.items()
            ]
            + [(name, os.environ[name]) for name in _OPTIONAL_ENV_FLAGS if name in os.environ]
        )
    )
    if force:
        _is_oss_cutlass_moe.cache_clear()
    environment = MoEEnvironment(
        sm=get_sm_version(),
        available_deps=available,
        env_flags=env_flags,
        oss_cutlass_moe=_is_oss_cutlass_moe(),
    )
    logger.debug(
        f"collected MoE environment: sm={environment.sm} deps={available} "
        f"flags={env_flags} ({environment.fingerprint()})"
    )
    _CACHED_ENVIRONMENT = environment
    return environment


def reset_moe_environment_cache() -> None:
    """Drop the cached probe result. For tests that change probe outcomes."""
    global _CACHED_ENVIRONMENT
    _CACHED_ENVIRONMENT = None
    _is_oss_cutlass_moe.cache_clear()


@contextmanager
def override_moe_environment(environment: MoEEnvironment):
    """Temporarily override the collected MoE selection environment."""
    global _OVERRIDE_ENVIRONMENT
    previous = _OVERRIDE_ENVIRONMENT
    _OVERRIDE_ENVIRONMENT = environment
    try:
        yield environment
    finally:
        _OVERRIDE_ENVIRONMENT = previous
