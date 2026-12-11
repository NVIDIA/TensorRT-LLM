# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_router_feed``: the decode MoE router reads an FP32 copy of its input written by the
post-attention residual join, instead of casting the input in a separate launch.

On a call of more than ``ROUTER_FP32_MIN_ROWS - 1`` rows with the BF16x3 router off, the built-in
``MuseSparkOpenMoE.router_logits`` computes ``router(hidden.to(float32)) * metap_multiplier``:
one cast launch over ``[rows, 8192]``, then the FP32 router GEMM. Under ``dep_router_overlap``
that cast is the first launch of the side-stream router chain, beside the pool projection.

The MoE input ``hidden`` is the ``next_input`` the layer's post-attention residual join
(``add_attn._add_after_rmsnorm_and_norm``) writes in one kernel,
``_gated_residual_after_rmsnorm_kernel``, as BF16. ``DepFeedResidual`` (a mixin in front of that
join's class) runs ``gated_residual_feed_kernel`` instead on the calls it takes: the built-in
kernel's statements in the same order, plus one more store of the BF16-rounded next input
widened to FP32 into a second tensor, ``feed``. Widening BF16 to FP32 is exact, so ``feed``
holds ``next_input.to(float32)`` bit for bit; the residual stream and the BF16 next input are
the built-in kernel's bits.

``router_logits`` then gives the router ``feed`` when ``hidden`` is that call's ``next_input``
(the same tensor object) and the built-in call would take its FP32 cuBLAS path; the GEMM call is
the built-in one (same shape, dtype and strides), so the logits are the built-in bits. Any other
call returns None and the built-in ``router_logits`` runs. Numerics class V.

Ordering: ``feed`` is written on the layer's stream before the MoE call; the router chain on
the side stream waits for the layer's stream (``moe.route_beside_pool``) before it reads it.
Lifetime: ``route_beside_pool`` keeps a reference to ``feed`` (``pending``) until the layer's
stream has waited for the side stream, so no allocation on the layer's stream can reuse its
block while the router GEMM reads it, inside a CUDA-graph capture as well. Outside a capture
the caching allocator is also told of the side-stream use (``record_stream``).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

try:  # host tooling without Triton loads the module for its host-side logic
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - every served image has Triton
    triton = tl = None

#: The built-in router's FP32 cuBLAS path takes calls of more than 128 rows when the BF16x3
#: router is off (``MuseSparkOpenMoE.router_logits``); fewer rows run its fused Triton paths.
ROUTER_FP32_MIN_ROWS = 129
#: The width the built-in fused residual kernel and the router are written for.
HIDDEN = 8192
#: The class the mixin goes in front of.
BUILTIN_RESIDUAL = "MuseSparkOpenGatedResidual"


if triton is not None:

    @triton.jit
    def gated_residual_feed_kernel(
        out_ptr,  # [T, HIDDEN] fp32, the new residual stream
        residual_ptr,  # [T, HIDDEN] fp32, the old one
        branch_ptr,  # [T, HIDDEN] branch output, activation dtype
        gain_ptr,  # [HIDDEN] (1 + w) when HAS_GAIN, else unread
        alpha_ptr,  # [HIDDEN] fp32
        beta_ptr,  # [HIDDEN] fp32
        eps,
        next_out_ptr,
        next_weight_ptr,
        next_eps,
        feed_ptr,  # [T, HIDDEN] fp32: the next input as stored at next_out_ptr, widened
        HIDDEN: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_GAIN: tl.constexpr,
        NORM_FP32_RESIDUAL: tl.constexpr,
    ):
        """``_gated_residual_after_rmsnorm_kernel`` with ``FUSE_NEXT_NORM``, plus the feed store."""
        token = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < HIDDEN
        base = token * HIDDEN + offs

        branch = tl.load(branch_ptr + base, mask=mask, other=0.0)
        scaled = branch.to(tl.float32)
        if HAS_GAIN:
            gain = tl.load(gain_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            scaled = (scaled * gain).to(branch.dtype).to(tl.float32)
        variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
        normed = (scaled * tl.rsqrt(variance + eps)).to(branch.dtype).to(tl.float32)

        residual = tl.load(residual_ptr + base, mask=mask, other=0.0).to(tl.float32)
        alpha = tl.load(alpha_ptr + offs, mask=mask, other=0.0)
        beta = tl.load(beta_ptr + offs, mask=mask, other=0.0)
        updated = alpha * residual + beta * normed
        tl.store(out_ptr + base, updated, mask=mask)
        if NORM_FP32_RESIDUAL:
            next_input = updated
        else:
            next_input = updated.to(branch.dtype).to(tl.float32)
        next_variance = tl.sum(next_input * next_input, axis=0) / HIDDEN
        next_weight = tl.load(next_weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        next_output = next_input * tl.rsqrt(next_variance + next_eps)
        next_output = next_output * (next_weight + 1.0)
        stored = next_output.to(next_out_ptr.dtype.element_ty)
        tl.store(next_out_ptr + base, stored, mask=mask)
        tl.store(feed_ptr + base, stored.to(tl.float32), mask=mask)
else:  # pragma: no cover
    gated_residual_feed_kernel = None


def takes(module, residual, branch, next_norm, gain) -> bool:
    """Whether a residual join call is one the feed kernel runs: the built-in method would run
    ``_gated_residual_after_rmsnorm_kernel`` (its fused arm, not the cluster boundary of 32
    rows or fewer), on a call the router's FP32 cuBLAS path would also take. Host-side reads."""
    if torch.compiler.is_compiling() or not getattr(module, "_fused_enabled", False):
        return False
    if not (isinstance(residual, torch.Tensor) and isinstance(branch, torch.Tensor)):
        return False
    return bool(
        residual.is_cuda
        and residual.dtype == torch.float32
        and branch.dtype == torch.bfloat16
        and residual.ndim == 2
        and residual.shape == branch.shape
        and residual.shape[0] >= ROUTER_FP32_MIN_ROWS
        and residual.shape[1] == HIDDEN
        and residual.is_contiguous()
        and branch.is_contiguous()
        and getattr(next_norm, "use_gemma", False)
        and next_norm.weight.dtype == branch.dtype
        and next_norm.weight.is_contiguous()
        and (gain is None or (gain.dtype == branch.dtype and gain.is_contiguous()))
    )


class DepFeedResidual:
    """Mixin in front of a layer's post-attention ``MuseSparkOpenGatedResidual``: a taken
    ``_add_after_rmsnorm_and_norm`` call also writes the FP32 feed and keeps
    ``(next_input, feed)`` for the layer's MoE call (``_dep_feed``)."""

    _dep_feed: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def _add_after_rmsnorm_and_norm(self, residual, branch, eps, next_norm, gain=None):
        self._dep_feed = None
        if not takes(self, residual, branch, next_norm, gain):
            return super()._add_after_rmsnorm_and_norm(residual, branch, eps, next_norm, gain)
        from tensorrt_llm._torch.models import modeling_musespark_open as builtin

        alpha, beta = self.coefficients()
        updated = torch.empty_like(residual)
        next_input = torch.empty_like(branch)
        feed = torch.empty(branch.shape, dtype=torch.float32, device=branch.device)
        gated_residual_feed_kernel[(residual.shape[0],)](
            updated,
            residual,
            branch,
            gain if gain is not None else alpha,
            alpha,
            beta,
            eps,
            next_input,
            next_norm.weight,
            next_norm.variance_epsilon,
            feed,
            HIDDEN=residual.shape[-1],
            BLOCK_H=triton.next_power_of_2(residual.shape[-1]),
            HAS_GAIN=gain is not None,
            NORM_FP32_RESIDUAL=self._preqkv_norm_fp32,
            num_warps=builtin._RESIDUAL_NUM_WARPS,
        )
        self._dep_feed = (next_input, feed)
        return updated, next_input


def pending(moe, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
    """The FP32 feed the layer's residual join wrote for ``hidden_states``, not yet used, or
    None. Does not consume it (``router_logits`` does)."""
    source = getattr(moe, "_dep_feed_from", None)
    pair = getattr(source, "_dep_feed", None) if source is not None else None
    if pair is None or pair[0] is not hidden_states:
        return None
    return pair[1]


def router_logits(moe, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
    """The router logits from the layer's feed, or None for a call the built-in
    ``router_logits`` runs (no feed for this input, or a call its FP32 cuBLAS path would not
    take). The feed is used once."""
    source = getattr(moe, "_dep_feed_from", None)
    pair = getattr(source, "_dep_feed", None) if source is not None else None
    if pair is None or pair[0] is not hidden_states:
        return None
    source._dep_feed = None
    if (
        torch.compiler.is_compiling()
        or getattr(moe, "_bf16x3_router_enabled", False)
        or hidden_states.ndim != 2
        or hidden_states.shape[0] < ROUTER_FP32_MIN_ROWS
    ):
        return None
    feed = pair[1]
    if feed.is_cuda and not torch.cuda.is_current_stream_capturing():
        feed.record_stream(torch.cuda.current_stream(feed.device))
    return moe.router(feed) * moe.metap_multiplier


def check(model) -> None:
    """Refuse a model whose layers do not carry the built-in post-attention residual join.

    Raises:
        ValueError: naming the layers that carry another class.
    """
    wrong = [
        layer.layer_idx
        for layer in model.layers
        if not any(cls.__name__ == BUILTIN_RESIDUAL for cls in type(layer.add_attn).__mro__)
    ]
    if wrong:
        raise ValueError(
            f"[musespark_open dep] dep_router_feed re-classes the built-in post-attention "
            f"residual join; layers {wrong} carry another class"
        )


_CLASSES: dict = {}


def _with_mixin(base: type) -> type:
    if issubclass(base, DepFeedResidual):
        return base
    if base not in _CLASSES:
        _CLASSES[base] = type(
            "DepFeedResidualOver" + base.__name__,
            (DepFeedResidual, base),
            {"__module__": __name__},
        )
    return _CLASSES[base]


def install(model) -> List[int]:
    """Re-class every layer's post-attention residual join with the mixin and point the layer's
    MoE at it (``_dep_feed_from``); returns the layers. Checks every layer first.

    Raises:
        ValueError: as ``check``.
    """
    check(model)
    changed = []
    for layer in model.layers:
        join = layer.add_attn
        mixed = _with_mixin(type(join))
        if type(join) is not mixed:
            join.__class__ = mixed
        # A plain attribute, not a registered submodule: the join stays out of the MoE's
        # module tree, parameters and state dict.
        object.__setattr__(layer.feed_forward, "_dep_feed_from", join)
        changed.append(layer.layer_idx)
    return changed
