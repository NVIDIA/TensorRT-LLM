# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A fixed FlashInfer tactic for the BF16 expert calls of a stage's context steps (opt-in knob).

Layers 0 and 61 keep the checkpoint's BF16 experts on the built-in FlashInfer TRTLLM-Gen BF16
leaf (``prefill_cutedsl_experts`` keeps it for them). That leaf asks FlashInfer's own
``AutoTuner`` for a ``flashinfer::trtllm_bf16_moe`` tactic, and a context server never tunes
FlashInfer for this op, so every call takes the op's untuned fallback: of the token tiles it
offers at 256 rows per expert (64 and 128) the launcher takes the first, 64.

With ``MUSESPARK_OPEN_PP_BF16_EXPERT_TILE=128`` every BF16 expert layer of the stage runs its
calls of ``MIN_ROWS..MAX_ROWS`` rows (the context steps of at least 4096 tokens) at the fixed
tactic ``PINNED_TACTIC`` -- token tile 128, config 0 -- on every stage alike, with no tuning
and no per-rank timing. Every other call, and every other FlashInfer op, keeps the chooser it
had. The pin acts in the forward's thread only, while the wrapped expert forward runs, so a
CUDA graph captured around the call records the pinned kernels. If the pinned tactic is not
among the op's valid tactics for a call's shape, that call keeps the op's own choice (logged
once).

Numerics: bitwise. Every FlashInfer BF16 MoE tactic at these shapes reduces each output
element over the same K order in FP32 (BF16 in, BF16 weights, FP32 accumulate); a sweep of
all 361 tactics on the checkpoint's layer 0 / 61 experts gave rows bit-identical to the
fallback's at 4096 and 8192 rows. ``MUSESPARK_OPEN_PP_BF16_EXPERT_TILE_CHECK=<n>`` re-checks
it on the served call: the first ``n`` eager calls of each layer (never inside a CUDA graph
capture) also run unpinned twice, and the per-(token, slot) rows of the three calls are
compared bit for bit and logged.

``MUSESPARK_OPEN_PP_BF16_EXPERT_TILE_MIN_ROWS=<rows>`` (``MIN_ROWS_FLOOR..MAX_ROWS``; unset =
``MIN_ROWS``) lowers the smallest call the pin acts on, so the partial context steps (request
tails, small packed steps) of the BF16 expert layers run the pinned tile too; untuned, those calls
also take the 32- or 64-row fallback tile. A call whose shape does not offer the pinned tactic keeps
the op's own choice, as above. ``MUSESPARK_OPEN_PP_BF16_EXPERT_TILE_SMALL=64`` pins token tile
64 (config 0) for the calls of ``MIN_ROWS_FLOOR`` rows up to that floor (exclusive), where tile 128
leaves most of an expert's tile empty. Same numerics argument: every tactic reduces in the same K
order.

Unset (or ``off``), nothing is installed and the stage is the built-in one.
"""

from __future__ import annotations

import os
import threading
import types
from typing import Any, List, Optional, Sequence, Tuple

import torch

from tensorrt_llm.logger import logger

from ... import dispatch as _dispatch
from ..._tep import module as _tep_module

#: The knob: unset or ``off`` (the default) installs nothing; ``128`` pins token tile 128.
ENV = "MUSESPARK_OPEN_PP_BF16_EXPERT_TILE"
#: The in-situ bitwise check: the number of eager calls per layer to check (default 0).
CHECK_ENV = "MUSESPARK_OPEN_PP_BF16_EXPERT_TILE_CHECK"
#: The FlashInfer op whose tactic is pinned.
OP = "flashinfer::trtllm_bf16_moe"
#: The tactics the knob accepts, by its value: ``[tile_N, config]`` of the FlashInfer launcher.
TACTICS = {"128": (128, 0)}
#: The rows of the calls the pin acts on: the context steps of 4096..8192 tokens.
MIN_ROWS = 4096
MAX_ROWS = 8192
#: The knob that lowers the pin's row floor below ``MIN_ROWS``, and the lowest floor it accepts.
MIN_ROWS_ENV = "MUSESPARK_OPEN_PP_BF16_EXPERT_TILE_MIN_ROWS"
MIN_ROWS_FLOOR = 1024
#: The knob for the calls below the row floor: unset or ``off`` keeps their own choice.
SMALL_ENV = "MUSESPARK_OPEN_PP_BF16_EXPERT_TILE_SMALL"
SMALL_TACTICS = {"64": (64, 0)}
#: The experts of every MoE layer (the leaf must hold all of them on a stage).
EXPERTS = 256


def knob() -> Optional[Tuple[int, int]]:
    """The pinned ``(tile_N, config)`` the environment asks for, or None when the knob is off.

    Raises:
        ValueError: for a value other than unset, ``off`` or a key of ``TACTICS``.
    """
    value = os.environ.get(ENV, "").strip().lower()
    if value in ("", "off", "0"):
        return None
    if value not in TACTICS:
        raise ValueError(
            f"{_dispatch.TAG} {ENV}={value!r}: expected one of off, {', '.join(sorted(TACTICS))}"
        )
    return TACTICS[value]


def min_rows() -> int:
    """The smallest call the pin acts on (``MIN_ROWS_ENV``, default ``MIN_ROWS``).

    Raises:
        ValueError: for a value that is not an integer in ``MIN_ROWS_FLOOR..MAX_ROWS``.
    """
    value = os.environ.get(MIN_ROWS_ENV, "").strip()
    if not value:
        return MIN_ROWS
    try:
        rows = int(value)
    except ValueError as error:
        raise ValueError(f"{_dispatch.TAG} {MIN_ROWS_ENV}={value!r} is not an integer") from error
    if not MIN_ROWS_FLOOR <= rows <= MAX_ROWS:
        raise ValueError(
            f"{_dispatch.TAG} {MIN_ROWS_ENV}={value!r}: expected {MIN_ROWS_FLOOR}..{MAX_ROWS}"
        )
    return rows


def small_knob() -> Optional[Tuple[int, int]]:
    """The ``(tile_N, config)`` for the calls below the row floor, or None (``SMALL_ENV``).

    Raises:
        ValueError: for a value other than unset, ``off`` or a key of ``SMALL_TACTICS``.
    """
    value = os.environ.get(SMALL_ENV, "").strip().lower()
    if value in ("", "off", "0"):
        return None
    if value not in SMALL_TACTICS:
        raise ValueError(
            f"{_dispatch.TAG} {SMALL_ENV}={value!r}: expected one of off, "
            f"{', '.join(sorted(SMALL_TACTICS))}"
        )
    return SMALL_TACTICS[value]


def check_calls() -> int:
    """The eager calls per layer the in-situ bitwise check covers (``CHECK_ENV``, default 0)."""
    value = os.environ.get(CHECK_ENV, "").strip()
    if not value:
        return 0
    try:
        count = int(value)
    except ValueError as error:
        raise ValueError(f"{_dispatch.TAG} {CHECK_ENV}={value!r} is not an integer") from error
    if count < 0:
        raise ValueError(f"{_dispatch.TAG} {CHECK_ENV}={value!r} is negative")
    return count


class _Pin(threading.local):
    """The tactic pinned in this thread while a wrapped expert forward runs, else None."""

    tactic: Optional[Tuple[int, int]] = None


_PIN = _Pin()
_CHOOSER_LOCK = threading.Lock()
#: (layer, rows bucket, capturing) of the pinned calls already logged.
_LOGGED: set = set()


def _tactic_key(tactic: Any) -> Optional[Tuple[int, ...]]:
    try:
        return tuple(int(v) for v in tactic)
    except TypeError:
        return None


def _install_chooser() -> None:
    """Route the FlashInfer ``AutoTuner`` singleton's ``choose_one`` through the thread's pin.

    Idempotent. Outside a pinned forward (every other op, every other thread, every unwrapped
    call) the call is the tuner's own ``choose_one`` unchanged.
    """
    from flashinfer.autotuner import AutoTuner

    with _CHOOSER_LOCK:
        tuner = AutoTuner.get()
        if getattr(tuner, "_musespark_open_pp_tile_pin", False):
            return
        own = tuner.choose_one

        def choose_one(custom_op, runners, tuning_config, inputs, **kwargs):
            pinned = _PIN.tactic
            if pinned is None or custom_op != OP or not runners:
                return own(custom_op, runners, tuning_config, inputs, **kwargs)
            try:
                valid = {_tactic_key(t) for t in runners[0].get_valid_tactics(inputs, None)}
            except Exception as error:  # noqa: BLE001 - an unknown shape keeps the op's own choice
                valid = set()
                reason = repr(error)
            else:
                reason = "not among the op's valid tactics"
            if tuple(pinned) not in valid:
                key = ("invalid", tuple(tuple(getattr(t, "shape", ())) for t in inputs[:6]))
                if key not in _LOGGED:
                    _LOGGED.add(key)
                    logger.warning(
                        f"{_dispatch.TAG} bf16_expert_tile: tactic {list(pinned)} for {OP} "
                        f"{reason} at this shape; the op's own choice is kept for it"
                    )
                return own(custom_op, runners, tuning_config, inputs, **kwargs)
            return runners[0], list(pinned)

        tuner.choose_one = choose_one
        tuner._musespark_open_pp_tile_pin = True


def refusal(moe) -> Optional[str]:
    """Why this MoE layer's experts are not the BF16 leaf the pin acts on, or None."""
    ring_buddy = _tep_module("kernels.replicated_experts.ring_buddy")
    if getattr(moe, "experts", None) is None:
        return "the layer has no routed experts"
    if getattr(moe.experts, "comm", None) is not None:
        return "the layer has an external MoE communication strategy"
    if ring_buddy.expert_format(moe) != "bf16":
        return "the experts are not the FlashInfer TRTLLM-Gen BF16 leaf"
    backend = ring_buddy._backend(moe)
    if (
        getattr(backend, "num_slots", None) != EXPERTS
        or getattr(backend, "expert_size_per_partition", None) != EXPERTS
        or getattr(backend, "slot_start", None) != 0
    ):
        return f"the leaf does not hold all {EXPERTS} experts from slot 0"
    return None


def _clone(result: Any) -> Any:
    if isinstance(result, torch.Tensor):
        return result.clone()
    if isinstance(result, (list, tuple)):
        return type(result)(_clone(item) for item in result)
    return result


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype in (torch.bfloat16, torch.float16):
        return tensor.view(torch.int16)
    if tensor.dtype == torch.float32:
        return tensor.view(torch.int32)
    return tensor


#: The (token, slot) rows compared per chunk (bounds the check's transient memory).
_CHUNK = 8192


def _diff(ref: Any, other: Any) -> dict:
    """Compare two calls' per-(token, slot) expert rows bit for bit, chunk by chunk.

    A finalized call returns the output itself. An unfinalized one returns ``[gemm2_output,
    expert_weights, expanded_idx_to_permuted_idx]``; its rows are gathered through the call's
    own permutation (the padding of the permuted rows depends on the tile).
    """
    if isinstance(ref, torch.Tensor) or isinstance(other, torch.Tensor):
        a, b = ref, other
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)) or a.shape != b.shape:
            return {"comparable": False}
        a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
        slots_a = slots_b = None
        count = a.shape[0]
    else:
        slots_a = ref[-1].reshape(-1).to(torch.int64)
        slots_b = other[-1].reshape(-1).to(torch.int64)
        if slots_a.shape != slots_b.shape:
            return {"comparable": False}
        a, b = ref[0], other[0]
        count = slots_a.numel()
    out = {
        "comparable": True,
        "rows": count,
        "differing": 0,
        "max_abs": 0.0,
        "elements": 0,
        "finite": 0,
        "nonzero": 0,
        "slot_masks_equal": True,
    }
    for begin in range(0, count, _CHUNK):
        end = min(begin + _CHUNK, count)
        if slots_a is None:
            ra, rb = a[begin:end], b[begin:end]
        else:
            ia, ib = slots_a[begin:end], slots_b[begin:end]
            va, vb = ia >= 0, ib >= 0
            if not torch.equal(va, vb):
                out["slot_masks_equal"] = False
                return out
            ra, rb = a[ia[va]], b[ib[vb]]
        out["differing"] += int((_bits(ra) != _bits(rb)).sum().item())
        if ra.numel():
            delta = (ra.float() - rb.float()).abs().nan_to_num(posinf=0.0, neginf=0.0)
            out["max_abs"] = max(out["max_abs"], float(delta.max().item()))
        out["elements"] += rb.numel()
        out["finite"] += int(torch.isfinite(rb.float()).sum().item())
        out["nonzero"] += int((rb != 0).sum().item())
    if not isinstance(ref, torch.Tensor) and len(ref) >= 2 and isinstance(ref[1], torch.Tensor):
        out["expert_weights_equal"] = bool(torch.equal(_bits(ref[1]), _bits(other[1])))
    return out


def _report(layer_idx: int, rows: int, repeat: dict, pinned: dict) -> None:
    """Log whether the pinned call's rows equal the unpinned call's bit for bit."""
    bitwise = bool(
        pinned.get("comparable") and pinned.get("slot_masks_equal") and pinned["differing"] == 0
    )
    elements = max(int(pinned.get("elements", 0)), 1)
    logger.info(
        f"{_dispatch.TAG} bf16_expert_tile check layer {layer_idx}: rows {rows}, pinned vs "
        f"built-in bitwise {bitwise} (differing elements {pinned.get('differing')} of "
        f"{pinned.get('elements')}, max abs {pinned.get('max_abs')}, slot masks equal "
        f"{pinned.get('slot_masks_equal')}, expert weights equal "
        f"{pinned.get('expert_weights_equal')}); built-in vs built-in differing "
        f"{repeat.get('differing')} (comparable {repeat.get('comparable')}); pinned rows "
        f"finite {pinned.get('finite', 0) / elements:.6f}, nonzero "
        f"{pinned.get('nonzero', 0) / elements:.6f}, (token, slot) rows {pinned.get('rows')}"
    )


def _wrap(
    moe,
    layer_idx: int,
    tactic: Tuple[int, int],
    checks: int,
    floor: int,
    small: Optional[Tuple[int, int]] = None,
) -> None:
    experts = moe.experts
    prior = experts.forward
    remaining = [checks]

    def forward(self, x, router_logits, *args, **kwargs):
        if (
            not isinstance(x, torch.Tensor)
            or x.dim() != 2
            or x.dtype != torch.bfloat16
            or not (MIN_ROWS_FLOOR if small is not None else floor) <= x.shape[0] <= MAX_ROWS
            or torch.compiler.is_compiling()
        ):
            return prior(x, router_logits, *args, **kwargs)
        rows = int(x.shape[0])
        call_tactic = tactic if rows >= floor else small
        capturing = torch.cuda.is_current_stream_capturing()
        key = (layer_idx, rows, capturing)
        if key not in _LOGGED and len(_LOGGED) < 64:
            _LOGGED.add(key)
            logger.info(
                f"{_dispatch.TAG} bf16_expert_tile: layer {layer_idx} call of {rows} rows runs "
                f"{OP} at tactic {list(call_tactic)} (capturing {capturing})"
            )
        off = repeat = None
        if remaining[0] > 0 and not capturing:
            remaining[0] -= 1
            off = _clone(prior(x, router_logits, *args, **kwargs))
            repeat = _diff(off, prior(x, router_logits, *args, **kwargs))
        outer = _PIN.tactic
        _PIN.tactic = call_tactic
        try:
            result = prior(x, router_logits, *args, **kwargs)
        finally:
            _PIN.tactic = outer
        if off is not None:
            _report(layer_idx, rows, repeat, _diff(off, result))
            del off
            torch.cuda.empty_cache()
        return result

    experts.forward = types.MethodType(forward, experts)


def install(text_model, mapping) -> List[int]:
    """Pin the BF16 expert layers of the stage when the knob is on; returns the layer indices.

    Collective over the stages: the knob's value and the check count must agree on every stage,
    else every stage raises ValueError (the knob is a job-wide environment variable: set it on
    every stage or on none). A stage without a BF16 expert layer installs nothing (stages 1 and
    2 of the 62-layer split). Knob off: returns [] at once, with no collective and without
    importing or touching FlashInfer.
    """
    tactic = knob()
    if tactic is None:
        return []
    checks = check_calls()
    floor = min_rows()
    small = small_knob()
    local = (list(tactic), checks, floor, list(small) if small else None)
    seen: Sequence[Any] = (
        [local] if _dispatch.group_size(mapping) <= 1 else _dispatch._allgather(mapping, local)
    )
    if any(tuple(map(str, other)) != tuple(map(str, local)) for other in seen):
        raise ValueError(
            f"{_dispatch.TAG} bf16_expert_tile: the stages disagree on {ENV} / {CHECK_ENV} / "
            f"{MIN_ROWS_ENV} / {SMALL_ENV}: "
            f"{[list(other) for other in seen]}"
        )

    def build():
        layers, skipped = [], {}
        for layer in _dispatch.owned_layers(text_model):
            reason = refusal(layer.feed_forward)
            if reason is None:
                layers.append(layer)
            else:
                skipped[layer.layer_idx] = reason
        _install_chooser()
        return layers, skipped

    layers, skipped = _dispatch.agreed_install(mapping, build, (ValueError, ImportError))
    for layer in layers:
        _wrap(layer.feed_forward, int(layer.layer_idx), tactic, checks, floor, small)
    installed = [int(layer.layer_idx) for layer in layers]
    logger.info(
        f"{_dispatch.TAG} bf16_expert_tile: {ENV} pins {OP} to tactic {list(tactic)} for the "
        f"{floor}..{MAX_ROWS}-row expert calls of layers {installed} (tactic "
        f"{list(small) if small else None} for the {MIN_ROWS_FLOOR}..{floor - 1}-row ones) on stage "
        f"{text_model._pp_stage} (in-situ check of {checks} eager calls per layer); "
        f"{len(skipped)} other layers keep their expert call"
    )
    return installed
