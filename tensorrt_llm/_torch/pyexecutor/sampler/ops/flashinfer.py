# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FlashInfer-accelerated sampling kernels.

The flashinfer import is guarded so this module stays importable without it;
each op then raises an ImportError when called. ``TorchSampler`` checks
availability in its constructor.

Randomness is supplied either as a ``generator`` (host-side ``torch.Generator``,
for eager paths) or as stateless ``seed``/``offset`` device tensors, which are
required under CUDA graph capture. Explicit ``seed``/``offset`` take precedence.

Every op is ``@_compiler_disable``d to keep one clean Dynamo graph break per op
instead of a per-call break from tracing flashinfer's lazy JIT bootstrap.

Dtype contract: FlashInfer sampling kernels operate on ``float32`` logits /
probabilities (except ``top_k_mask_logits_op``, which preserves
``float32``/``float16``/``bfloat16``); ``softmax_op`` and
``compute_probs_from_logits_op`` always return ``float32`` probabilities.
"""

import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Optional, TypeVar, Union, cast

import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

_OpT = TypeVar("_OpT", bound=Callable[..., Any])


def _compiler_disable(fn: _OpT) -> _OpT:
    """``torch.compiler.disable``, typed: the torch stub is untyped and would
    fail strict static analysis if applied directly."""
    return cast(_OpT, torch.compiler.disable(fn))


if IS_FLASHINFER_AVAILABLE:
    import flashinfer.sampling
    import flashinfer.topk
else:

    class _FlashInferUnavailable:
        """Placeholder that raises on first use instead of a bare NameError."""

        def __getattr__(self, name: str) -> Any:
            raise ImportError(
                "flashinfer is required for the FlashInfer sampling ops but is "
                "not installed; please install the version pinned in "
                "requirements.txt."
            )

    flashinfer = _FlashInferUnavailable()  # type: ignore[assignment]

SeedOrTensor = Union[int, torch.Tensor]

# Optional replacements of three FlashInfer sampling calls, installed by a model
# at load time. Each returns its result, or None to keep the stock call for that
# input; None (the default) leaves every op below unchanged.
#
# ``flashinfer.sampling.top_p_renorm_probs`` with per-row ``top_p`` tensors:
_TOP_P_RENORM_OVERRIDE: Optional[Callable[[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]] = (
    None
)
# ``flashinfer.sampling.softmax(logits, temperature)``:
_SOFTMAX_OVERRIDE: Optional[
    Callable[[torch.Tensor, Optional[torch.Tensor]], Optional[torch.Tensor]]
] = None
# ``flashinfer.sampling.sampling_from_probs(probs, deterministic=True)`` with
# ``seed`` / ``offset`` tensors, returning the int32 tokens:
_SAMPLING_FROM_PROBS_OVERRIDE: Optional[
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Optional[torch.Tensor]]
] = None
# A replacement for all of compute_probs_from_logits_op (logits, temperatures,
# top_k, top_p) -> probs, tried before its steps. It returns None to decline an
# input, which then takes the steps.
_COMPUTE_PROBS_OVERRIDE: Optional[
    Callable[
        [torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        Optional[torch.Tensor],
    ]
] = None


# MV2-EXCEPTION(op): set_top_p_renorm_override / set_softmax_override / set_sampling_from_probs_override - the M3.1
# targets install their top-p renorm, softmax and sampling-from-probs ops for the FlashInfer sampling leaves the
# speculative workers call; those worker sampling methods are static helpers of the shared SpecWorkerBase with no model-
# owned override point. None keeps FlashInfer.
def set_top_p_renorm_override(
    fn: Optional[Callable[[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]],
) -> None:
    """Install (or, with None, remove) the top-p renorm override used by
    ``top_p_renorm_probs_op`` and ``compute_probs_from_logits_op``."""
    global _TOP_P_RENORM_OVERRIDE
    _TOP_P_RENORM_OVERRIDE = fn


def set_softmax_override(
    fn: Optional[Callable[[torch.Tensor, Optional[torch.Tensor]], Optional[torch.Tensor]]],
) -> None:
    """Install (or, with None, remove) the softmax override used by
    ``softmax_op`` and ``compute_probs_from_logits_op``."""
    global _SOFTMAX_OVERRIDE
    _SOFTMAX_OVERRIDE = fn


def set_sampling_from_probs_override(
    fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Optional[torch.Tensor]]],
) -> None:
    """Install (or, with None, remove) the override ``sampling_from_probs_op``
    consults when it is called with ``seed`` / ``offset`` tensors, no generator
    and no NaN check."""
    global _SAMPLING_FROM_PROBS_OVERRIDE
    _SAMPLING_FROM_PROBS_OVERRIDE = fn


# MV2-EXCEPTION(op): set_compute_probs_override - a model installs one op for the speculative workers' probability
# computation (softmax with temperature, then the top-p renorm) where it matches those steps; the workers' sampling
# methods are static helpers of the shared SpecWorkerBase with no model-owned override point. None keeps the steps.
def set_compute_probs_override(
    fn: Optional[
        Callable[
            [torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
            Optional[torch.Tensor],
        ]
    ],
) -> None:
    """Install (or, with None, remove) the override `compute_probs_from_logits_op`
    tries first with `(logits, temperatures, top_k, top_p)`."""
    global _COMPUTE_PROBS_OVERRIDE
    _COMPUTE_PROBS_OVERRIDE = fn


def _softmax(logits: torch.Tensor, temperature: Optional[torch.Tensor]) -> torch.Tensor:
    if _SOFTMAX_OVERRIDE is not None:
        overridden = _SOFTMAX_OVERRIDE(logits, temperature)
        if overridden is not None:
            return overridden
    return flashinfer.sampling.softmax(logits, temperature, enable_pdl=get_env_enable_pdl())


def _top_p_renorm_probs(probs: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    if _TOP_P_RENORM_OVERRIDE is not None:
        overridden = _TOP_P_RENORM_OVERRIDE(probs, top_p)
        if overridden is not None:
            return overridden
    return flashinfer.sampling.top_p_renorm_probs(probs, top_p)


@_compiler_disable
def radix_topk_op(
    values: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sorted top-k via flashinfer's radix-select kernel.

    Drop-in for ``torch.topk(values, k, dim=-1, sorted=True)`` on 2D inputs:
    returns ``(values, indices)`` with values descending and int64 indices;
    like torch.topk, the index order among equal values is unspecified.
    O(n) radix select — much faster than torch.topk on large rows, but with a
    fixed per-call cost that torch.topk undercuts on small rows (see
    ``beam_search._beam_topk`` for the size-dispatching entry point).

    ``deterministic=True``: the default collect pass races, which makes the
    order among equal values vary run to run. This op sits on the default beam
    path, where reproducible tie order matters for triage.
    """
    topk_values, topk_indices = flashinfer.top_k(values, k, sorted=True, deterministic=True)
    return topk_values, topk_indices


@_compiler_disable
def top_k_top_p_sampling_from_logits_op(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    generator: Optional[torch.Generator] = None,
    seed: Optional[SeedOrTensor] = None,
    offset: Optional[SeedOrTensor] = None,
    check_nan: bool = False,
) -> torch.Tensor:
    """Fused top-k + top-p sampling from pre-softmax logits.

    Randomness: pass ``generator`` (eager) or ``seed``/``offset`` (CUDA graph);
    see module docstring for the full contract.
    """
    tokens: torch.Tensor = flashinfer.sampling.top_k_top_p_sampling_from_logits(
        logits,
        top_k=top_k,
        top_p=top_p,
        filter_apply_order="top_k_first",
        deterministic=True,
        check_nan=check_nan,
        generator=generator,
        seed=seed,
        offset=offset,
    )
    return tokens


@_compiler_disable
def top_k_top_p_sampling_from_probs_op(
    probs: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    generator: Optional[torch.Generator] = None,
    seed: Optional[SeedOrTensor] = None,
    offset: Optional[SeedOrTensor] = None,
    check_nan: bool = False,
) -> torch.Tensor:
    """Fused top-k + top-p filtering and sampling from a probability distribution.

    ``filter_apply_order="top_k_first"`` matches the renorm pipeline (top-k, then
    top-p over the renormalized survivors). Sampling straight from probs skips
    the filtered full-vocab tensor that separate renorm + sample would
    materialize, so this is the cheapest way to terminate a renorm chain --
    at the cost that no filter may run after it.
    Randomness: pass ``generator`` (eager) or ``seed``/``offset`` (CUDA graph);
    see module docstring for the full contract.
    """
    tokens: torch.Tensor = flashinfer.sampling.top_k_top_p_sampling_from_probs(
        probs,
        top_k=top_k,
        top_p=top_p,
        filter_apply_order="top_k_first",
        deterministic=True,
        check_nan=check_nan,
        generator=generator,
        seed=seed,
        offset=offset,
    )
    return tokens


@_compiler_disable
def sampling_from_probs_op(
    probs: torch.Tensor,
    *,
    generator: Optional[torch.Generator] = None,
    seed: Optional[SeedOrTensor] = None,
    offset: Optional[SeedOrTensor] = None,
    check_nan: bool = False,
) -> torch.Tensor:
    """Categorical sampling from probabilities.

    Randomness: pass ``generator`` (eager) or ``seed``/``offset`` (CUDA graph);
    see module docstring for the full contract.
    """
    if (
        _SAMPLING_FROM_PROBS_OVERRIDE is not None
        and generator is None
        and not check_nan
        and isinstance(seed, torch.Tensor)
        and isinstance(offset, torch.Tensor)
    ):
        overridden = _SAMPLING_FROM_PROBS_OVERRIDE(probs, seed, offset)
        if overridden is not None:
            return overridden
    tokens: torch.Tensor = flashinfer.sampling.sampling_from_probs(
        probs,
        deterministic=True,
        check_nan=check_nan,
        generator=generator,
        seed=seed,
        offset=offset,
    )
    return tokens


@_compiler_disable
def top_k_sampling_from_probs_op(
    probs: torch.Tensor,
    top_k: torch.Tensor,
    *,
    generator: Optional[torch.Generator] = None,
    seed: Optional[SeedOrTensor] = None,
    offset: Optional[SeedOrTensor] = None,
    check_nan: bool = False,
) -> torch.Tensor:
    """Top-k filtered sampling from probabilities.

    Randomness: pass ``generator`` (eager) or ``seed``/``offset`` (CUDA graph);
    see module docstring for the full contract.
    """
    tokens: torch.Tensor = flashinfer.sampling.top_k_sampling_from_probs(
        probs,
        top_k=top_k,
        deterministic=True,
        check_nan=check_nan,
        generator=generator,
        seed=seed,
        offset=offset,
    )
    return tokens


@_compiler_disable
def top_p_sampling_from_probs_op(
    probs: torch.Tensor,
    top_p: torch.Tensor,
    *,
    generator: Optional[torch.Generator] = None,
    seed: Optional[SeedOrTensor] = None,
    offset: Optional[SeedOrTensor] = None,
    check_nan: bool = False,
) -> torch.Tensor:
    """Top-p filtered sampling from probabilities.

    Randomness: pass ``generator`` (eager) or ``seed``/``offset`` (CUDA graph);
    see module docstring for the full contract.
    """
    tokens: torch.Tensor = flashinfer.sampling.top_p_sampling_from_probs(
        probs,
        top_p=top_p,
        deterministic=True,
        check_nan=check_nan,
        generator=generator,
        seed=seed,
        offset=offset,
    )
    return tokens


# The four ops below wrap the mask -> softmax -> renorm pipeline stages 1:1.
# The wrappers exist so callers stay importable without flashinfer installed
# (the flashinfer import above is guarded); softmax_op additionally centralizes
# the PDL env decision.


@_compiler_disable
def softmax_op(
    logits: torch.Tensor,
    temperature: Optional[torch.Tensor],
) -> torch.Tensor:
    probs: torch.Tensor = _softmax(logits, temperature)
    return probs


@_compiler_disable
def top_k_mask_logits_op(
    logits: torch.Tensor,
    top_k: torch.Tensor,
) -> torch.Tensor:
    masked: torch.Tensor = flashinfer.sampling.top_k_mask_logits(logits, top_k)
    return masked


@_compiler_disable
def top_k_renorm_probs_op(
    probs: torch.Tensor,
    top_k: torch.Tensor,
) -> torch.Tensor:
    renormed: torch.Tensor = flashinfer.sampling.top_k_renorm_probs(probs, top_k)
    return renormed


@_compiler_disable
def top_p_renorm_probs_op(
    probs: torch.Tensor,
    top_p: torch.Tensor,
) -> torch.Tensor:
    renormed: torch.Tensor = _top_p_renorm_probs(probs, top_p)
    return renormed


@_compiler_disable
def compute_probs_from_logits_op(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: Optional[torch.Tensor] = None,
    top_p: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """FlashInfer fast path for compute_probs_from_logits with per-request tensors.

    Used by the spec-decoding path where each request may have different
    temperature / top-k / top-p values.  Note: temperature is applied AFTER
    optional top-k masking (via fused flashinfer softmax+temp).
    """
    if _COMPUTE_PROBS_OVERRIDE is not None:
        overridden = _COMPUTE_PROBS_OVERRIDE(logits, temperatures, top_k, top_p)
        if overridden is not None:
            return overridden
    if top_k is not None:
        logits = flashinfer.sampling.top_k_mask_logits(logits, top_k)
    probs: torch.Tensor = _softmax(logits, temperatures)
    if top_p is not None:
        probs = _top_p_renorm_probs(probs, top_p)
    return probs


# ---------------------------------------------------------------------------
# Speculative-decoding samplers (per-request tensor params). These build on the
# flashinfer ops above, sharing only vanilla's greedy-temperature threshold;
# used by the speculative-decoding paths (one-model draft sampling, rejection
# sampling).
# ---------------------------------------------------------------------------


def sanitize_top_k(top_k: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Map ``top_k`` into a backend-safe range before top-k filtering.

    Per ``SamplingParams``, ``top_k == 0`` means "all logits" (top-k disabled),
    but the flashinfer top-k kernels (``top_k_mask_logits``) break on a literal
    0 — they mask the entire row (all-zero probs). Map any non-positive value
    (and any oversized disable sentinel such as ``INT32_MAX``) to
    ``vocab_size`` (== keep all tokens), leaving genuine top_k values
    untouched.
    """
    return top_k.clamp(max=vocab_size).masked_fill_(top_k <= 0, vocab_size)


@torch.compile(options={"max-autotune": True})
def compute_probs_from_logits(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: Optional[torch.Tensor],
    top_p: Optional[torch.Tensor],
) -> torch.Tensor:
    """Compute filtered+normalized probs via flashinfer (hard dependency).

    ``temperatures``, ``top_k``, ``top_p`` are per-request tensors matching the
    spec-decoding call site in interface.py. A ``None`` top_k / top_p skips that
    filter's kernel.
    """
    if top_k is not None:
        top_k = sanitize_top_k(top_k, logits.shape[-1])

    return compute_probs_from_logits_op(logits, temperatures, top_k, top_p)


def resolve_advanced_sampling_filters(
    advanced_sampling_mode: "AdvancedSamplingMode",
    top_k: Optional[torch.Tensor],
    top_p: Optional[torch.Tensor],
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Resolve advanced_sampling_mode to effective (top_k, top_p) tensors.

    A filter the mode disables (via ``skips_top_k`` / ``skips_top_p``), or one already
    None, becomes None so the downstream op skips that kernel; kept filters pass through
    unchanged (the op sanitizes top_k internally).
    """
    eff_top_k = None if advanced_sampling_mode.skips_top_k or top_k is None else top_k
    eff_top_p = None if advanced_sampling_mode.skips_top_p or top_p is None else top_p
    return eff_top_k, eff_top_p


@torch.compile(options={"max-autotune": True})
def sample_from_logits_op(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: Optional[torch.Tensor] = None,
    top_p: Optional[torch.Tensor] = None,
    seed: Optional[torch.Tensor] = None,
    offset: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """CUDA-graph compatible one-model sampler; returns sampled tokens.

    ``top_k`` / ``top_p`` are None when the caller's advanced_sampling_mode disables that
    filter.
    """
    if top_k is not None:
        top_k = sanitize_top_k(top_k, logits.shape[-1])
        logits = top_k_mask_logits_op(logits, top_k)
    probs = softmax_op(logits, temperatures)
    if top_p is not None:
        return top_p_sampling_from_probs_op(probs, top_p, seed=seed, offset=offset)
    return sampling_from_probs_op(probs, seed=seed, offset=offset)


_sampling_module_build: Optional[threading.Thread] = None


def _build_sampling_module() -> None:
    try:
        flashinfer.sampling.get_sampling_module()
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "flashinfer sampling module prewarm failed; it will be built "
            f"lazily on first use. {type(e).__name__}: {e}"
        )


def _build_sampling_module_in_background(device: int) -> None:
    start = time.perf_counter()
    try:
        torch.cuda.set_device(device)
        flashinfer.sampling.get_sampling_module()
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "flashinfer sampling module background build failed; the warmup "
            f"builds it again. {type(e).__name__}: {e}"
        )
        return
    logger.info(
        f"flashinfer sampling module background build done in {time.perf_counter() - start:.1f}s"
    )


def start_sampling_module_build() -> None:
    """Start the build of flashinfer's sampling kernels on a background thread.

    The build does not use the model, so it can run while the model loads.
    ``warmup_sampling_module`` waits for it. After a thread starts, later calls
    do nothing. If the thread cannot start, the warmup builds the module.
    If the executor creation fails, the build continues. Its nvcc jobs can
    continue after the process exits.
    """
    global _sampling_module_build
    if (
        not IS_FLASHINFER_AVAILABLE
        or _sampling_module_build is not None
        or not torch.cuda.is_available()
    ):
        return
    try:
        build = threading.Thread(
            target=_build_sampling_module_in_background,
            # A new thread starts on CUDA device 0. Thus the thread gets the
            # current device of the caller.
            args=(torch.cuda.current_device(),),
            name="flashinfer-sampling-build",
            daemon=True,
        )
        build.start()
    except RuntimeError as e:
        logger.warning(
            "flashinfer sampling module background build did not start; the "
            f"warmup builds it. {type(e).__name__}: {e}"
        )
        return
    _sampling_module_build = build


@_compiler_disable
def warmup_sampling_module() -> None:
    """Build flashinfer's sampling kernels now instead of on first use.

    flashinfer ships these kernels as source, so the first sampling call runs
    nvcc inline (~90s with a cold cache). Doing that inside the executor loop
    stalls the rank past the hang detector's threshold. Cheap no-op once built.
    If ``start_sampling_module_build`` started a build, this waits for it first.

    Best-effort, like the neighbouring pre-JIT warmups: this runs ahead of every
    guard in ``warmup()``, so a broken JIT toolchain must not abort startup for
    deployments that never sample non-greedily. Ones that do will raise at the
    real call site instead.
    """
    if not IS_FLASHINFER_AVAILABLE:
        return
    if _sampling_module_build is not None:
        _sampling_module_build.join()
    _build_sampling_module()


_topk_module_ready: Optional[bool] = None


def topk_module_ready() -> bool:
    """Whether flashinfer's top-k kernels load without a JIT build.

    Decided once per process: beam search keeps a single top-k kernel for its
    lifetime because the two kernels order equal values differently.
    """
    global _topk_module_ready
    if _topk_module_ready is None:
        ready = False
        if IS_FLASHINFER_AVAILABLE:
            try:
                from flashinfer.jit.topk import gen_topk_module

                ready = bool(gen_topk_module().is_compiled)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"flashinfer topk module probe failed. {type(e).__name__}: {e}")
        _topk_module_ready = ready
    return _topk_module_ready


def _build_topk_module() -> None:
    try:
        flashinfer.topk.get_topk_module()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"flashinfer topk module background build failed. {type(e).__name__}: {e}")


@_compiler_disable
def warmup_topk_module() -> None:
    """Load flashinfer's top-k kernels if built, else build them off the startup path.

    Since flashinfer 0.7.2 the topk module also compiles CUB's batched top-k,
    ~10 minutes from a cold cache: too long for the hang detector when built
    lazily on the first beam step, and too long for launcher ready timeouts
    when built synchronously here. A cold cache therefore builds on a daemon
    thread while this process's beam search stays on torch.topk
    (``topk_module_ready``); the next start picks up the cached kernels.
    Best-effort like ``warmup_sampling_module``.
    """
    if not IS_FLASHINFER_AVAILABLE:
        return
    if topk_module_ready():
        try:
            flashinfer.topk.get_topk_module()
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "flashinfer topk module prewarm failed; it will be built "
                f"lazily on first use. {type(e).__name__}: {e}"
            )
        return
    logger.info(
        "flashinfer topk module is not built; beam search uses torch.topk in this "
        "process while the kernels build in the background."
    )
    threading.Thread(target=_build_topk_module, name="flashinfer-topk-build", daemon=True).start()


@torch.compile(options={"max-autotune": True})
def sampling_batch_spec_dec_one_model_for_rejection(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: Optional[torch.Tensor],
    top_p: Optional[torch.Tensor],
    seed: Optional[torch.Tensor] = None,
    offset: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draft sampler returning tokens AND probs for the downstream rejection-sampling path."""
    # Rejection sampling relies on flashinfer's seed/offset support for
    # determinism and cross-rank consistency.
    probs = compute_probs_from_logits(logits, temperatures, top_k, top_p)
    tokens = sampling_from_probs_op(probs, seed=seed, offset=offset)
    return tokens, probs
