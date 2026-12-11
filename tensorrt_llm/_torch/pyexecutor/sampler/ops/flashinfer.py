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
"""

import threading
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

_TopPRenormOverride = Callable[[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]
_SoftmaxOverride = Callable[[torch.Tensor, Optional[torch.Tensor]], Optional[torch.Tensor]]

# Optional replacements a model installs at load time. Each returns its result,
# or None to keep the stock call for that input. None (the default) leaves every
# op below unchanged.
_TOP_P_RENORM_OVERRIDE: Optional[_TopPRenormOverride] = None
_SOFTMAX_OVERRIDE: Optional[_SoftmaxOverride] = None

# Whether the stock top-p renorm runs FlashInfer's deterministic mode. The default
# mode aggregates with order-dependent float atomics, so ranks that sample on
# their own can disagree on near-threshold tokens; a model that needs identical
# probs on every rank turns this on.
_TOP_P_RENORM_DETERMINISTIC = False


def set_top_p_renorm_override(fn: Optional[_TopPRenormOverride]) -> None:
    """Install (or, with None, remove) the replacement of
    ``flashinfer.sampling.top_p_renorm_probs(probs, top_p)`` with per-row
    ``top_p`` tensors, used by ``top_p_renorm_probs_op`` and
    ``compute_probs_from_logits_op``."""
    global _TOP_P_RENORM_OVERRIDE
    _TOP_P_RENORM_OVERRIDE = fn


def set_softmax_override(fn: Optional[_SoftmaxOverride]) -> None:
    """Install (or, with None, remove) the replacement of
    ``flashinfer.sampling.softmax(logits, temperature)``, used by ``softmax_op``
    and ``compute_probs_from_logits_op``."""
    global _SOFTMAX_OVERRIDE
    _SOFTMAX_OVERRIDE = fn


def set_top_p_renorm_deterministic(enabled: bool) -> None:
    """Run the stock top-p renorm in FlashInfer's deterministic mode (or, with
    False, its default mode) in this process."""
    global _TOP_P_RENORM_DETERMINISTIC
    _TOP_P_RENORM_DETERMINISTIC = bool(enabled)


def installed_top_p_renorm_override() -> Optional[_TopPRenormOverride]:
    """The installed top-p renorm override, or None."""
    return _TOP_P_RENORM_OVERRIDE


def installed_softmax_override() -> Optional[_SoftmaxOverride]:
    """The installed softmax override, or None."""
    return _SOFTMAX_OVERRIDE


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
    if _SOFTMAX_OVERRIDE is not None:
        overridden = _SOFTMAX_OVERRIDE(logits, temperature)
        if overridden is not None:
            return overridden
    probs: torch.Tensor = flashinfer.sampling.softmax(
        logits, temperature, enable_pdl=get_env_enable_pdl()
    )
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


def _top_p_renorm_probs(probs: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    if _TOP_P_RENORM_OVERRIDE is not None:
        overridden = _TOP_P_RENORM_OVERRIDE(probs, top_p)
        if overridden is not None:
            return overridden
    renormed: torch.Tensor
    if _TOP_P_RENORM_DETERMINISTIC:
        renormed = flashinfer.sampling.top_p_renorm_probs(probs, top_p, is_deterministic=True)
    else:
        renormed = flashinfer.sampling.top_p_renorm_probs(probs, top_p)
    return renormed


@_compiler_disable
def top_p_renorm_probs_op(
    probs: torch.Tensor,
    top_p: torch.Tensor,
) -> torch.Tensor:
    return _top_p_renorm_probs(probs, top_p)


def _fused_verify_probs(
    logits: torch.Tensor, temperatures: torch.Tensor, top_p: torch.Tensor
) -> Optional[torch.Tensor]:
    """Softmax + top-p renorm in one launch, bit for bit the two installed
    overrides in sequence, when a model armed it (``m31_fused_probs.prebuild``),
    the softmax override is FlashInfer-exact and the top-p override takes this
    call; None otherwise."""
    from . import m31_fused_probs

    if not m31_fused_probs.armed() or not getattr(_SOFTMAX_OVERRIDE, "m31_flashinfer_exact", False):
        return None
    takes = getattr(_TOP_P_RENORM_OVERRIDE, "m31_keep_all_takes", None)
    if takes is None or not takes(int(logits.shape[0]), top_p, logits.device):
        return None
    return m31_fused_probs.compute_probs(logits, temperatures, top_p, bool(get_env_enable_pdl()))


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
    if top_k is None and top_p is not None and _SOFTMAX_OVERRIDE is not None:
        fused = _fused_verify_probs(logits, temperatures, top_p)
        if fused is not None:
            return fused
    if top_k is not None:
        logits = flashinfer.sampling.top_k_mask_logits(logits, top_k)
    probs: Optional[torch.Tensor] = (
        _SOFTMAX_OVERRIDE(logits, temperatures) if _SOFTMAX_OVERRIDE is not None else None
    )
    if probs is None:
        probs = flashinfer.sampling.softmax(logits, temperatures, enable_pdl=get_env_enable_pdl())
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


@_compiler_disable
def warmup_sampling_module() -> None:
    """Build flashinfer's sampling kernels now instead of on first use.

    flashinfer ships these kernels as source, so the first sampling call runs
    nvcc inline (~90s with a cold cache). Doing that inside the executor loop
    stalls the rank past the hang detector's threshold. Cheap no-op once built.

    Best-effort, like the neighbouring pre-JIT warmups: this runs ahead of every
    guard in ``warmup()``, so a broken JIT toolchain must not abort startup for
    deployments that never sample non-greedily. Ones that do will raise at the
    real call site instead.
    """
    if not IS_FLASHINFER_AVAILABLE:
        return
    try:
        flashinfer.sampling.get_sampling_module()
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "flashinfer sampling module prewarm failed; it will be built "
            f"lazily on first use. {type(e).__name__}: {e}"
        )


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
