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
"""In-place weight refit for the FlashInfer b12x MoE wrapper.

FlashInfer packs the b12x weights once and keeps the packed copies in private
caches. Captured CUDA graphs address these copies. This module writes new weights
into the same GPU memory, so the captured graphs stay valid and use the new weights.

FlashInfer has no public function for this operation. This module thus uses private
names of ``flashinfer.fused_moe.cute_dsl.blackwell_sm12x`` in flashinfer-python 0.7.3.
The wrapper caches the folded alpha in ``_folded_w1_alpha`` and its key in ``_folded_w1_alpha_key``.
A FlashInfer update that adds another copy or cache can leave stale data without an
error. ``test_b12x_refit_updates_captured_graph`` detects such a change.
"""

import dataclasses
from types import ModuleType
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from flashinfer import B12xMoEWrapper

# The keyword arguments of ``B12xMoEWrapper.run`` that hold weight data.
B12xWeights = dict[str, torch.Tensor | None]

_PACKED_INPUTS = (
    "w1_weight",
    "w1_weight_sf",
    "w1_alpha",
    "w2_weight",
    "w2_weight_sf",
    "w2_alpha",
)
# The refit writes only these entries. Extend the refit before you add an entry.
_REFIT_INPUTS = frozenset({*_PACKED_INPUTS, "fc2_input_scale", "input_global_scale"})
_W4A16_PACKED_FIELDS = (
    "w13",
    "w13_scale",
    "w13_global_scale",
    "w2",
    "w2_scale",
    "w2_global_scale",
)


def can_refit_in_place(live: B12xWeights | None, updated: B12xWeights) -> bool:
    """Return whether ``updated`` fits into the memory of ``live``.

    The FP4 weights are views of module parameters, so a refit already wrote them.
    If the parameters moved, the refit cannot reuse the packed copies. An entry that
    the refit does not know also needs a new wrapper.
    """
    if live is None or live.keys() != updated.keys() or not updated.keys() <= _REFIT_INPUTS:
        return False
    for name, new in updated.items():
        old = live[name]
        if (old is None) != (new is None):
            return False
        if old is not None and (old.shape != new.shape or old.dtype != new.dtype):
            return False
    return all(
        live[name].data_ptr() == updated[name].data_ptr() for name in ("w1_weight", "w2_weight")
    )


def refit_in_place(wrapper: "B12xMoEWrapper", live: B12xWeights, updated: B12xWeights) -> None:
    """Write ``updated`` into the memory that ``wrapper`` and its graphs address.

    The caller must make sure that no batch uses the weights.

    Args:
        wrapper: The ``B12xMoEWrapper`` that runs the layer.
        live: The weights that the layer passes to ``wrapper.run``.
        updated: The new weights. :func:`can_refit_in_place` must accept them.
    """
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    # Inference tensors accept an update in place only in inference mode.
    with torch.inference_mode():
        if wrapper.quant_mode == "w4a16":
            _refit_w4a16(moe_dispatch, wrapper, live, updated)
        else:
            _refit_nvfp4(moe_dispatch, wrapper, live, updated)


def _copy_inputs(live: B12xWeights, updated: B12xWeights) -> None:
    for name, new in updated.items():
        if new is not None:
            _copy_into(live[name], new)


def _copy_into(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Copy ``src`` into ``dst`` unless both are the same memory."""
    if dst.data_ptr() == src.data_ptr():
        return
    if dst.shape != src.shape or dst.dtype != src.dtype:
        raise RuntimeError(
            f"b12x refit cannot write {src.dtype} {tuple(src.shape)} into "
            f"{dst.dtype} {tuple(dst.shape)}."
        )
    if dst.dtype == torch.float4_e2m1fn_x2:
        # This dtype does not support ``copy_``.
        dst, src = dst.view(torch.uint8), src.view(torch.uint8)
    dst.copy_(src)


def _refit_w4a16(
    moe_dispatch: ModuleType, wrapper: "B12xMoEWrapper", live: B12xWeights, updated: B12xWeights
) -> None:
    options = dict(
        activation=wrapper.activation,
        params_dtype=wrapper.output_dtype,
        source_format=wrapper.source_format,
    )
    # This call returns the copy that the graphs address if the layer ran before.
    packed = moe_dispatch._get_w4a16_packed_weights(
        **{name: live[name] for name in _PACKED_INPUTS}, **options
    )
    _copy_inputs(live, updated)
    fresh = moe_dispatch.prepare_w4a16_packed_weights(
        *(live[name] for name in _PACKED_INPUTS), **options
    )
    for name in _W4A16_PACKED_FIELDS:
        _copy_into(getattr(packed, name), getattr(fresh, name))


def _folded_alpha_key(
    w1_alpha: torch.Tensor, input_global_scale: torch.Tensor
) -> tuple[int, int, int | None, int | None]:
    return (
        w1_alpha.data_ptr(),
        input_global_scale.data_ptr(),
        None if w1_alpha.is_inference() else w1_alpha._version,
        None if input_global_scale.is_inference() else input_global_scale._version,
    )


def _refit_nvfp4(
    moe_dispatch: ModuleType, wrapper: "B12xMoEWrapper", live: B12xWeights, updated: B12xWeights
) -> None:
    caches = (
        moe_dispatch._WEIGHT_CACHE,
        moe_dispatch._PADDED_SCALE_CACHE,
        moe_dispatch._PADDED_FP4_CACHE,
    )
    views = wrapper._weight_views
    _copy_inputs(live, updated)
    input_global_scale = live.get("input_global_scale")
    folded = getattr(wrapper, "_folded_w1_alpha", None)
    use_folded = wrapper.quant_mode == "nvfp4" and input_global_scale is not None
    if use_folded:
        if folded is not None:
            refolded = (
                live["w1_alpha"].to(torch.float32) * input_global_scale.to(torch.float32)
            ).contiguous()
            _copy_into(folded, refolded)
            wrapper._folded_w1_alpha_key = _folded_alpha_key(live["w1_alpha"], input_global_scale)
        elif views is not None:
            raise RuntimeError(
                "b12x refit expected wrapper._folded_w1_alpha for NVFP4 input_global_scale."
            )

    pointers = {live[name].data_ptr() for name in _PACKED_INPUTS}
    if folded is not None:
        pointers.add(folded.data_ptr())
    # The cached copies are stale now. ``views`` keeps the memory that the graphs use.
    _drop_cached_copies(caches, pointers)
    if views is None:
        return
    # FlashInfer attaches cache eviction hooks to the tensors that it gets. Short-lived
    # views have the same addresses, and their hooks do not accumulate on ``live``.
    source = {name: live[name].detach() for name in _PACKED_INPUTS}
    if use_folded:
        source["w1_alpha"] = folded.detach()
    fresh = moe_dispatch._prepare_weight_views(
        w1_fp4=source["w1_weight"],
        w1_blockscale=source["w1_weight_sf"],
        w2_fp4=source["w2_weight"],
        w2_blockscale=source["w2_weight_sf"],
        w1_alphas=source["w1_alpha"],
        w2_alphas=source["w2_alpha"],
        n=wrapper.intermediate_size,
        k=wrapper.hidden_size,
        quant_mode=wrapper.quant_mode,
        activation=wrapper.activation,
    )
    # FlashInfer makes these copies at first use. Make them if ``views`` has them.
    if views.legacy_materialized:
        fresh.ensure_legacy()
    if views._padded_w13_sf_storage is not None:
        fresh.padded_scales()
    for field in dataclasses.fields(views):
        old, new = getattr(views, field.name), getattr(fresh, field.name)
        if isinstance(old, torch.Tensor):
            if not isinstance(new, torch.Tensor):
                raise RuntimeError(f"b12x refit found no new data for {field.name}.")
            _copy_into(old, new)
    # The next user of these caches must not get the temporary copies.
    _drop_cached_copies(caches, pointers)


def _drop_cached_copies(caches: tuple[dict, ...], pointers: set[int]) -> None:
    for cache in caches:
        for key in [key for key in cache if _mentions(key, pointers)]:
            cache.pop(key, None)


def _mentions(key: object, pointers: set[int]) -> bool:
    if isinstance(key, tuple):
        return any(_mentions(item, pointers) for item in key)
    return type(key) is int and key in pointers
