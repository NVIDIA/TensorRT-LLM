# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_mk_front_join``: a decode layer's FFN-side residual join runs ``dep_mk_join2`` (``join2.cuh``).

Each decoder layer joins its branches twice with ``MuseSparkOpenGatedResidual._add_after_rmsnorm_and_norm``:
``add_attn`` (no gain; under ``dep_router_feed`` its ``DepFeedResidual`` form, which also writes the
FP32 feed) and ``add_ffn`` (the post-FFN norm's gain). On more than 32 rows the built-in method runs
the Triton ``_gated_residual_after_rmsnorm_kernel`` (the feed form ``router_feed``'s copy of it), one
latency-bound 512-thread program per row. ``JoinFast`` (a mixin put in front of the join's class
after the weights load) runs the matching ``dep_mk_join2`` variant instead on the calls it takes; every
other call (32 rows or fewer, other dtypes or widths, compiling) runs the class behind.

``SITES`` names the joins the lever re-classes: ``add_ffn`` only. Its successor is the next layer's
QKV + prep launch, which starts its weight prologue under the join once the join triggers its
dependents. The mixin also handles the ``dep_router_feed`` form of ``add_attn``, but that site is
not listed: there it keeps the feed kernel.
The variant follows the row count: rows that fit one CTA per SM run the register form (``lean`` off),
larger calls the 62-register form that holds two CTAs per SM.

Numerics class V: the variant's outputs are the Triton kernel's bits by construction, and ``install``
proves every variant it will run against the built-in kernel on this device (seeded inputs, and the
first layer's loaded parameters) at the row counts it takes before re-classing anything; on any
difference it raises, on every rank alike. ``model._dep_join_stats`` counts the taken calls.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from . import join2 as _j2

TAG = "[musespark_open dep]"
#: The calls the built-in method gives to ``cluster_boundary`` (32 rows or fewer) keep it.
MIN_ROWS = 33
#: The row counts of the install proof: the band edges and the DEP16 per-rank sizes.
PROOF_ROWS: Tuple[int, ...] = (33, 64, 136, 176, 208, 232, 240, 256)
BUILTIN_RESIDUAL = "MuseSparkOpenGatedResidual"


#: The joins the lever re-classes.
SITES: Tuple[str, ...] = ("add_ffn",)

_VARIANTS: Dict[Tuple[bool, bool, bool, bool, int], _j2.Join2] = {}
_SMS: Dict[int, int] = {}


def lean_for(rows: int) -> bool:
    """Whether a call of ``rows`` rows runs the lean form: more rows than SMs (one 512-thread CTA
    per row)."""
    dev = torch.cuda.current_device()
    if dev not in _SMS:
        _SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return rows > _SMS[dev]


def variant(has_gain: bool, norm_fp32: bool, feed: bool, lean: bool) -> _j2.Join2:
    """The compiled variant for the current device (compiled once; before any capture)."""
    key = (has_gain, norm_fp32, feed, lean, torch.cuda.current_device())
    if key not in _VARIANTS:
        _VARIANTS[key] = _j2.Join2(has_gain=has_gain, norm_fp32=norm_fp32, feed=feed, lean=lean)
    return _VARIANTS[key]


def takes(module, residual, branch, next_norm, gain) -> bool:
    """Whether a join call is one the built-in method would give to the Triton kernel, at the shape
    ``dep_mk_join2`` is written for. Host-side reads only."""
    if torch.compiler.is_compiling() or not getattr(module, "_fused_enabled", False):
        return False
    # The kernel requests gain / alpha / beta before griddepcontrol.wait, so they must be the frozen-gate
    # cache's constants, not tensors computed by the kernels just in front of it.
    if not (
        getattr(module, "_cache_enabled", False) and getattr(module, "_alpha", None) is not None
    ):
        return False
    from tensorrt_llm._torch.models.modeling_musespark_open import _frozen_gate_cache_enabled

    if not _frozen_gate_cache_enabled():
        return False
    if not (isinstance(residual, torch.Tensor) and isinstance(branch, torch.Tensor)):
        return False
    return bool(
        residual.is_cuda
        and residual.dtype == torch.float32
        and branch.dtype == torch.bfloat16
        and residual.ndim == 2
        and residual.shape == branch.shape
        and residual.shape[0] >= MIN_ROWS
        and residual.shape[1] == _j2.HIDDEN
        and residual.is_contiguous()
        and branch.is_contiguous()
        and getattr(next_norm, "use_gemma", False)
        and next_norm.weight.dtype == torch.bfloat16
        and next_norm.weight.is_contiguous()
        and (gain is None or (gain.dtype == torch.bfloat16 and gain.is_contiguous()))
    )


def _stats(module) -> Dict[str, int]:
    stats = getattr(module, "_dep_join_stats", None)
    return stats if stats is not None else {}


class JoinFast:
    """Mixin in front of a layer's ``MuseSparkOpenGatedResidual`` (or its ``dep_router_feed`` form)."""

    _dep_join_stats: Optional[Dict[str, int]] = None

    def _add_after_rmsnorm_and_norm(self, residual, branch, eps, next_norm, gain=None):
        from ... import router_feed as _rf

        feed_form = isinstance(self, _rf.DepFeedResidual)
        if feed_form:
            if not _rf.takes(self, residual, branch, next_norm, gain) or not takes(
                self, residual, branch, next_norm, gain
            ):
                return super()._add_after_rmsnorm_and_norm(residual, branch, eps, next_norm, gain)
        elif not takes(self, residual, branch, next_norm, gain):
            return super()._add_after_rmsnorm_and_norm(residual, branch, eps, next_norm, gain)
        alpha, beta = self.coefficients()
        if not (
            alpha.dtype == torch.float32
            and beta.dtype == torch.float32
            and alpha.is_contiguous()
            and beta.is_contiguous()
        ):
            return super()._add_after_rmsnorm_and_norm(residual, branch, eps, next_norm, gain)
        j = variant(
            gain is not None, bool(self._preqkv_norm_fp32), feed_form, lean_for(residual.shape[0])
        )
        feed = (
            torch.empty(branch.shape, dtype=torch.float32, device=branch.device)
            if feed_form
            else None
        )
        updated, next_input = j(
            residual,
            branch,
            gain,
            alpha,
            beta,
            float(eps),
            next_norm.weight,
            float(next_norm.variance_epsilon),
            feed=feed,
        )
        if feed_form:
            self._dep_feed = (next_input, feed)
        stats = _stats(self)
        key = "feed" if feed_form else ("gain" if gain is not None else "plain")
        stats[key] = stats.get(key, 0) + 1
        return updated, next_input


_CLASSES: dict = {}


def _with_mixin(base: type) -> type:
    if issubclass(base, JoinFast):
        return base
    if base not in _CLASSES:
        _CLASSES[base] = type(
            "JoinFastOver" + base.__name__, (JoinFast, base), {"__module__": __name__}
        )
    return _CLASSES[base]


def _joins(
    model, sites: Tuple[str, ...] = SITES
) -> List[Tuple[object, str, object, Optional[torch.Tensor], bool]]:
    """(join module, site, next norm, gain, feed form) of every layer's joins in ``sites``, as the decoder
    layer calls them."""
    from ... import router_feed as _rf

    out = []
    layers = list(model.layers)
    for i, layer in enumerate(layers):
        for site in sites:
            join = getattr(layer, site)
            if not any(c.__name__ == BUILTIN_RESIDUAL for c in type(join).__mro__):
                raise ValueError(
                    f"{TAG} dep_mk_front_join: layer {layer.layer_idx} {site} is {type(join).__name__}"
                )
            if site == "add_attn":
                nxt, gain = layer.pre_ffn_norm, None
            else:
                nxt = layers[i + 1].pre_qkv_proj_norm if i + 1 < len(layers) else None
                gain = layer.post_ffn_norm.gain()
            out.append((join, site, nxt, gain, isinstance(join, _rf.DepFeedResidual)))
    return out


def install(model, rank0: bool = False) -> Dict[str, int]:
    """Compile the variants the layers will run, prove each bitwise against the built-in kernel on
    this device, then re-class every join. Once per model.

    Raises:
        ValueError: a join of another class, or a variant that differs from the built-in kernel.
    """
    joins = _joins(model)
    proven = set()
    for join, site, nxt, gain, feed_form in joins:
        if nxt is None:
            continue
        key = (gain is not None, bool(join._preqkv_norm_fp32), feed_form)
        if key in proven:
            continue
        alpha, beta = join.coefficients()
        g = gain.contiguous() if gain is not None else None
        bad = []
        for lean in (False, True):
            j = variant(*key, lean)
            rows = tuple(r for r in PROOF_ROWS if lean_for(r) == lean)
            bad += _j2.prove(j, rows)
            bad += _j2.prove(
                j,
                rows,
                params=(
                    g,
                    alpha.float().contiguous(),
                    beta.float().contiguous(),
                    nxt.weight,
                    1e-6,
                    float(nxt.variance_epsilon),
                ),
            )
        if bad:
            raise ValueError(
                f"{TAG} dep_mk_front_join: {j.name} differs from the built-in join at {bad}"
            )
        proven.add(key)
    stats: Dict[str, int] = {}
    for join, _, _, _, _ in joins:
        mixed = _with_mixin(type(join))
        if type(join) is not mixed:
            join.__class__ = mixed
        object.__setattr__(join, "_dep_join_stats", stats)
    model._dep_join_stats = stats
    if rank0:
        logger.info(
            f"{TAG} dep_mk_front_join: {len(joins)} residual joins re-classed; variants "
            f"{sorted(proven)} proven bitwise vs the built-in kernel at rows {PROOF_ROWS}"
        )
    return {"joins": len(joins), "variants": len(proven)}
