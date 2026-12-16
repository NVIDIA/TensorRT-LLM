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
"""Recurrent state a model declares from its configuration.

A model class answers ``get_recurrent_state_spec()`` with one entry per target-model layer: the
layer's kind and, for a recurrent layer, the planes of base state it carries from one step to the
next. The declaration is derived from the configuration alone, so it is available before a cache
manager exists, and it describes the model rather than one rank: shapes are whole, and each plane
says how the ranks that share a request split it.

Speculative buffers such as replay history are not base state; they are declared as regions (see
``pyexecutor/kv_cache/REGIONS_DEVELOPER_GUIDE.md``).

``pyexecutor/kv_cache/mamba_cache_manager/RECURRENT_STATE_DEVELOPER_GUIDE.md`` describes how the
declaration is found and what else a recurrent family provides.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Literal, TypeVar

import torch

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
    from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole

__all__ = [
    "LayerKind",
    "LayerStateSpec",
    "PlaneShard",
    "RecurrentStateSpec",
    "StatePlaneSpec",
    "build_mamba_layer_masks",
    "mamba_params_from_recurrent_state_spec",
    "recurrent_state_cache_fields",
    "recurrent_state_spec_from_mamba_params",
    "validate_ssm_state_storage",
]


_Provider = TypeVar("_Provider", bound=Callable)


def recurrent_state_cache_fields(
    *fields: str, base: Callable | None = None
) -> Callable[[_Provider], _Provider]:
    """Declare the checkpoint fields that affect a state provider or storage transform.

    A wrapper can include the fields of a fixed decoder with ``base``.
    Providers without a complete field declaration bypass the cache.
    """

    def register(provider: _Provider) -> _Provider:
        inherited = () if base is None else getattr(base, "recurrent_state_cache_fields", None)
        if inherited is not None:
            setattr(provider, "recurrent_state_cache_fields", inherited + fields)
        return provider

    return register


class LayerKind(Enum):
    """What one model layer keeps between steps."""

    ATTENTION = "attention"
    RECURRENT = "recurrent"
    NONE = "none"


@dataclass(frozen=True)
class PlaneShard:
    """How the ranks that share a request split one state plane.

    Attributes:
        axis: Axis of the per-slot shape split evenly across those ranks; ``None`` when every
            rank holds the whole plane.
        sections: Sizes of the consecutive sections along ``axis``. A rank holds each section's
            size divided by the number of ranks, rounded down. Empty when the axis is one
            section.
    """

    axis: int | None = None
    sections: tuple[int, ...] = ()


@dataclass(frozen=True)
class StatePlaneSpec:
    """One plane of base recurrent state of a layer.

    Attributes:
        role: Buffer role of the plane.
        shape: Physical storage shape of one slot, before any split across ranks.
        dtype: Element type of the backing buffer.
        shard: How the ranks that share a request split the plane.
        encoding: Optional target-defined storage encoding identifier when the backing tensor
            packs state differently from the plain logical layout (e.g. quantized codes with
            inline scales). ``None`` denotes the standard unpacked layout.
        logical_shape: Logical (unpacked) shape of one slot when ``encoding`` packs the plane
            into a different physical ``shape``. ``None`` means ``shape`` is also the logical
            shape.
    """

    role: DataRole
    shape: tuple[int, ...]
    dtype: torch.dtype
    shard: PlaneShard = PlaneShard()
    encoding: str | None = None
    logical_shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if any(dim <= 0 for dim in self.shape):
            raise ValueError(f"Plane {self.role!r} shape must be positive: {self.shape}")
        if self.encoding is not None and not self.encoding:
            raise ValueError(f"Plane {self.role!r} encoding must be a non-empty string or None")
        if self.logical_shape is not None:
            if any(dim <= 0 for dim in self.logical_shape):
                raise ValueError(
                    f"Plane {self.role!r} logical_shape must be positive: {self.logical_shape}"
                )
            if self.encoding is None:
                raise ValueError(
                    f"Plane {self.role!r} declares logical_shape={self.logical_shape} without an "
                    "encoding"
                )
            if self.logical_shape == self.shape:
                object.__setattr__(self, "logical_shape", None)
        axis, sections = self.shard.axis, self.shard.sections
        if axis is None:
            if sections:
                raise ValueError(f"Plane {self.role!r} has sections but no sharded axis")
            return
        if not 0 <= axis < len(self.shape):
            raise ValueError(
                f"Plane {self.role!r} is sharded on axis {axis}, outside its shape {self.shape}"
            )
        if sections and sum(sections) != self.shape[axis]:
            raise ValueError(
                f"Sections {sections} of plane {self.role!r} do not add up to its sharded "
                f"axis of size {self.shape[axis]}"
            )
        if self.logical_shape is not None:
            if not 0 <= axis < len(self.logical_shape):
                raise ValueError(
                    f"Plane {self.role!r} is sharded on axis {axis}, outside its logical_shape "
                    f"{self.logical_shape}"
                )
            if self.logical_shape[axis] != self.shape[axis]:
                raise ValueError(
                    f"Plane {self.role!r} sharded axis {axis} size ({self.shape[axis]}) must "
                    f"match logical_shape ({self.logical_shape[axis]})"
                )

    @property
    def effective_logical_shape(self) -> tuple[int, ...]:
        """Logical per-slot shape of this plane, defaulting to ``shape`` when unpacked."""
        return self.logical_shape if self.logical_shape is not None else self.shape

    def local_shape(self, num_shards: int) -> tuple[int, ...]:
        """Return the physical shape of one slot on one of ``num_shards`` ranks."""
        axis = self.shard.axis
        if axis is None:
            return self.shape
        size = self.shape[axis]
        if size % num_shards != 0:
            raise ValueError(
                f"Axis {axis} of plane {self.role!r} has size {size}, which {num_shards} ranks "
                "cannot split evenly"
            )
        return self.shape[:axis] + (size // num_shards,) + self.shape[axis + 1 :]

    def local_logical_shape(self, num_shards: int) -> tuple[int, ...]:
        """Return the logical (unpacked) shape of one slot on one of ``num_shards`` ranks."""
        logical = self.effective_logical_shape
        axis = self.shard.axis
        if axis is None:
            return logical
        size = logical[axis]
        if size % num_shards != 0:
            raise ValueError(
                f"Axis {axis} of plane {self.role!r} has size {size}, which {num_shards} ranks "
                "cannot split evenly"
            )
        return logical[:axis] + (size // num_shards,) + logical[axis + 1 :]

    def local_sections(self, num_shards: int) -> tuple[int, ...]:
        """Return the section sizes on one of ``num_shards`` ranks sharing a request.

        Each section is divided on its own and rounded down, so the sizes add up to the local
        axis only when every section is a multiple of ``num_shards``.
        """
        return tuple(section // num_shards for section in self.shard.sections)


@dataclass(frozen=True)
class LayerStateSpec:
    """Kind of one model layer and, for a recurrent layer, its base-state planes."""

    kind: LayerKind
    planes: tuple[StatePlaneSpec, ...] = ()

    def __post_init__(self) -> None:
        if self.planes and self.kind is not LayerKind.RECURRENT:
            raise ValueError(f"A {self.kind.value} layer cannot carry recurrent state planes")
        roles = [plane.role for plane in self.planes]
        if len(set(roles)) != len(roles):
            raise ValueError(f"A layer declares a state plane role more than once: {roles}")

    def plane(self, role: DataRole) -> StatePlaneSpec | None:
        """Return the plane matching ``role`` in this layer, or ``None``."""
        for plane in self.planes:
            if plane.role == role:
                return plane
        return None


@dataclass(frozen=True)
class RecurrentStateSpec:
    """Layer kinds and base recurrent state of a target model.

    Attributes:
        layers: One entry per target-model layer; the position is the layer index. Draft layers
            appended for speculative decoding are not included.
    """

    layers: tuple[LayerStateSpec, ...]

    @property
    def recurrent_layer_mask(self) -> tuple[bool, ...]:
        """Whether each target-model layer carries recurrent state."""
        return tuple(layer.kind is LayerKind.RECURRENT for layer in self.layers)

    @property
    def attention_layer_mask(self) -> tuple[bool, ...]:
        """Whether each target-model layer keeps a KV cache."""
        return tuple(layer.kind is LayerKind.ATTENTION for layer in self.layers)

    def planes_for_role(self, role: DataRole) -> tuple[StatePlaneSpec, ...]:
        """Return all planes matching ``role`` across recurrent layers in layer order."""
        return tuple(
            plane
            for layer in self.layers
            if layer.kind is LayerKind.RECURRENT
            if (plane := layer.plane(role)) is not None
        )

    def with_plane_storage(
        self,
        role: DataRole,
        *,
        per_shard_shape: tuple[int, ...],
        dtype: torch.dtype,
        encoding: str,
    ) -> RecurrentStateSpec:
        """Return a copy where every recurrent layer's ``role`` plane uses packed storage.

        For a plane sharded along axis 0 without sections, ``per_shard_shape`` replaces the
        trailing axes after axis 0; for an unsharded plane, ``per_shard_shape`` replaces the
        entire physical shape. In both cases the original logical shape is preserved on
        ``logical_shape`` whenever the physical shape changes.

        Raises:
            ValueError: If no recurrent layer declares ``role``, or if a matching plane uses
                sharded sections or a sharded axis other than 0.
        """
        matched = False
        new_layers: list[LayerStateSpec] = []
        for layer in self.layers:
            if layer.kind is not LayerKind.RECURRENT:
                new_layers.append(layer)
                continue
            new_planes: list[StatePlaneSpec] = []
            for plane in layer.planes:
                if plane.role == role:
                    matched = True
                    if plane.shard.sections:
                        raise ValueError(
                            f"with_plane_storage does not support sectioned plane {plane.role!r} "
                            f"(sections={plane.shard.sections})"
                        )
                    if plane.shard.axis not in (None, 0):
                        raise ValueError(
                            f"with_plane_storage requires shard axis None or 0 for plane "
                            f"{plane.role!r}, got axis={plane.shard.axis}"
                        )
                    logical = plane.effective_logical_shape
                    new_shape = (
                        per_shard_shape
                        if plane.shard.axis is None
                        else (logical[0], *per_shard_shape)
                    )
                    new_planes.append(
                        replace(
                            plane,
                            shape=new_shape,
                            dtype=dtype,
                            encoding=encoding,
                            logical_shape=logical if new_shape != logical else None,
                        )
                    )
                else:
                    new_planes.append(plane)
            new_layers.append(replace(layer, planes=tuple(new_planes)))
        if not matched:
            raise ValueError(f"No recurrent layer declares state plane role {role!r}")
        return RecurrentStateSpec(layers=tuple(new_layers))


def _mamba_base_planes(
    params: MambaKVCacheParams,
    conv_sections: Literal["x_b_c", "q_k_v"] | tuple[int, ...],
) -> tuple[StatePlaneSpec, StatePlaneSpec]:
    """Return the convolution and SSM planes of a recurrent layer with the geometry of ``params``.

    Raises:
        ValueError: If ``conv_sections`` is neither order nor a tuple of positive sizes that
            add up to the convolution plane.
    """
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import MambaRole

    inner_dim = params.head_dim * params.num_heads
    grouped_dim = params.n_groups * params.state_size
    if conv_sections == "x_b_c":
        sections = (inner_dim, grouped_dim, grouped_dim)
    elif conv_sections == "q_k_v":
        sections = (grouped_dim, grouped_dim, inner_dim)
    elif isinstance(conv_sections, tuple):
        if not conv_sections or any(width <= 0 for width in conv_sections):
            raise ValueError("Explicit convolution sections must contain positive widths")
        sections = conv_sections
    else:
        raise ValueError(f"Unsupported convolution section order: {conv_sections!r}")
    conv_plane = StatePlaneSpec(
        role=MambaRole.CONV_STATE,
        shape=(inner_dim + 2 * grouped_dim, params.conv_kernel - 1),
        dtype=params.dtype,
        shard=PlaneShard(axis=0, sections=sections),
    )
    ssm_logical_shape = (params.num_heads, params.head_dim, params.state_size)
    ssm_storage_shape = (
        (params.num_heads, *params.ssm_state_storage_shape)
        if params.ssm_state_storage_shape is not None
        else ssm_logical_shape
    )
    ssm_plane = StatePlaneSpec(
        role=MambaRole.SSM_STATE,
        shape=ssm_storage_shape,
        dtype=(
            params.mamba_ssm_cache_dtype
            if params.mamba_ssm_cache_dtype is not None
            else params.dtype
        ),
        shard=PlaneShard(axis=0),
        encoding=params.ssm_state_encoding,
        logical_shape=(ssm_logical_shape if ssm_storage_shape != ssm_logical_shape else None),
    )
    return conv_plane, ssm_plane


def recurrent_state_spec_from_mamba_params(
    params: MambaKVCacheParams,
    *,
    conv_sections: Literal["x_b_c", "q_k_v"] | tuple[int, ...],
    extra_planes: Mapping[int, tuple[StatePlaneSpec, ...]] | None = None,
) -> RecurrentStateSpec:
    """Declare the state of a model whose recurrent layers share one Mamba-style geometry.

    Each recurrent layer gets a convolution plane ``[inner + 2 * grouped, conv_kernel - 1]`` and
    an SSM plane ``[num_heads, head_dim, state_size]``, where ``inner = head_dim * num_heads`` and
    ``grouped = n_groups * state_size``. Both are split across ranks along their first axis.

    Args:
        params: Geometry, target-layer masks and dtypes of the model.
        conv_sections: Order of the channel sections of the convolution plane: ``"x_b_c"`` is
            ``(inner, grouped, grouped)`` and ``"q_k_v"`` is ``(grouped, grouped, inner)``. A
            family with another split passes its positive section sizes.
        extra_planes: Further planes of individual layers, keyed by layer index.

    Returns:
        The declaration of the target-model layers.

    Raises:
        ValueError: If ``conv_sections`` is neither order nor a tuple of positive sizes that
            add up to the convolution plane.
    """
    conv_plane, ssm_plane = _mamba_base_planes(params, conv_sections)

    extra_planes = extra_planes or {}
    layers = []
    for layer_idx, (is_recurrent, is_attention) in enumerate(
        zip(params.mamba_layer_mask, params.target_full_attention_layer_mask, strict=True)
    ):
        if is_recurrent:
            kind, planes = LayerKind.RECURRENT, (conv_plane, ssm_plane)
        elif is_attention:
            kind, planes = LayerKind.ATTENTION, ()
        else:
            kind, planes = LayerKind.NONE, ()
        layers.append(LayerStateSpec(kind, planes + tuple(extra_planes.get(layer_idx, ()))))
    return RecurrentStateSpec(layers=tuple(layers))


def build_mamba_layer_masks(
    target_mamba_mask: Sequence[bool],
    target_attention_mask: Sequence[bool],
    num_draft_layers: int,
    *,
    is_draft: bool = False,
    use_separate_draft_kv_cache: bool = False,
) -> tuple[list[bool], list[bool]]:
    """Return ``(mamba_layer_mask, full_attention_layer_mask)`` for one cache manager.

    Target masks use target-model layer indices. Appended one-model draft layers use indices
    immediately following the target layers, so a draft-only manager receives target-sized false
    prefixes while a combined manager receives the concatenated target and draft layouts.
    """
    mamba = list(target_mamba_mask)
    attention = list(target_attention_mask)
    num_target = len(mamba)
    draft_attention = [True] * num_draft_layers
    if is_draft and num_draft_layers > 0:
        return (
            [False] * (num_target + num_draft_layers),
            [False] * num_target + draft_attention,
        )
    if use_separate_draft_kv_cache:
        return mamba, attention
    return (
        mamba + [False] * num_draft_layers,
        attention + draft_attention,
    )


def _extract_standard_base_planes(
    spec: RecurrentStateSpec,
) -> tuple[StatePlaneSpec, StatePlaneSpec]:
    """Validate and return the shared ``(CONV_STATE, SSM_STATE)`` planes of ``spec``."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import MambaRole

    recurrent_layers = [layer for layer in spec.layers if layer.kind is LayerKind.RECURRENT]
    if not recurrent_layers:
        raise ValueError("A declaration without a recurrent layer carries no state geometry")

    def _pair(layer: LayerStateSpec) -> tuple[StatePlaneSpec | None, StatePlaneSpec | None]:
        return layer.plane(MambaRole.CONV_STATE), layer.plane(MambaRole.SSM_STATE)

    conv, ssm = _pair(recurrent_layers[0])
    if conv is None or ssm is None:
        raise ValueError("A recurrent layer declares no convolution or no SSM plane")
    if any(_pair(layer) != (conv, ssm) for layer in recurrent_layers[1:]):
        raise ValueError("Recurrent layers declare different convolution or SSM planes")
    ssm_logical = ssm.effective_logical_shape
    if (
        len(conv.shape) != 2
        or conv.encoding is not None
        or len(ssm.shape) != 3
        or len(ssm_logical) != 3
        or conv.shard.axis != 0
        or not conv.shard.sections
        or any(width <= 0 for width in conv.shard.sections)
        or ssm.shard != PlaneShard(axis=0)
        or ssm_logical[2] < 1
    ):
        raise ValueError(
            f"The cache parameters cannot express the base state {conv} and {ssm}: these are not "
            "the planes that recurrent_state_spec_from_mamba_params declares"
        )
    return conv, ssm


def validate_ssm_state_storage(spec: RecurrentStateSpec | None, dtype: torch.dtype) -> None:
    """Check the final SSM planes after the target has applied its storage transform."""
    from .pyexecutor.kv_cache.mamba_cache_manager.common import MambaRole

    planes = spec.planes_for_role(MambaRole.SSM_STATE) if spec is not None else ()
    if any(plane.dtype != dtype for plane in planes):
        raise ValueError("SSM state plane dtype differs from the requested cache dtype")
    if dtype == torch.int8 and (not planes or any(plane.encoding is None for plane in planes)):
        raise ValueError(
            "mamba_ssm_cache_dtype='int8' requires the model class to "
            "declare an encoded recurrent-state plane via "
            "get_recurrent_state_spec or transform_recurrent_state_spec"
        )


def mamba_params_from_recurrent_state_spec(
    spec: RecurrentStateSpec, *, num_draft_layers: int = 0
) -> MambaKVCacheParams:
    """Return the Mamba-style cache parameters of a declaration.

    The inverse of :func:`recurrent_state_spec_from_mamba_params`: it validates and converts the
    convolution and SSM planes that function declares, including explicit convolution sections,
    and leaves family-specific planes (such as Qwen4Exp's PLE planes) out of
    :class:`MambaKVCacheParams`. The
    cache managers take one geometry for all recurrent layers, so these layers must declare the
    same two base planes.

    Args:
        spec: Declaration of the target-model layers.
        num_draft_layers: Number of layers appended for one-model speculative decoding.

    Returns:
        The geometry, target-layer masks and dtypes the cache managers are built from.

    Raises:
        ValueError: If no layer is recurrent, the recurrent layers differ in their convolution or
            SSM plane, or these planes are not the ones
            :func:`recurrent_state_spec_from_mamba_params` declares for some parameters.
    """
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams

    conv, ssm = _extract_standard_base_planes(spec)
    if ssm.dtype == torch.int8:
        validate_ssm_state_storage(spec, ssm.dtype)
    inexpressible = ValueError(
        f"The cache parameters cannot express the base state {conv} and {ssm}: these are not the "
        "planes that recurrent_state_spec_from_mamba_params declares"
    )
    sections = conv.shard.sections
    num_heads, head_dim, state_size = ssm.effective_logical_shape
    grouped_width = conv.shape[0] - num_heads * head_dim
    n_groups, remainder = divmod(grouped_width, 2 * state_size)
    if n_groups < 0 or remainder:
        raise inexpressible
    storage_tail = ssm.shape[1:]
    ssm_state_storage_shape = (
        storage_tail
        if ssm.encoding is not None and storage_tail != (head_dim, state_size)
        else None
    )
    params = MambaKVCacheParams(
        state_size=state_size,
        conv_kernel=conv.shape[1] + 1,
        num_heads=num_heads,
        n_groups=n_groups,
        head_dim=head_dim,
        mamba_layer_mask=list(spec.recurrent_layer_mask),
        target_full_attention_layer_mask=list(spec.attention_layer_mask),
        num_mamba_layers=sum(spec.recurrent_layer_mask),
        num_draft_layers=num_draft_layers,
        dtype=conv.dtype,
        mamba_ssm_cache_dtype=ssm.dtype,
        ssm_state_encoding=ssm.encoding,
        ssm_state_storage_shape=ssm_state_storage_shape,
    )
    if (conv, ssm) not in (
        _mamba_base_planes(params, "x_b_c"),
        _mamba_base_planes(params, "q_k_v"),
    ):
        if not sections or any(width <= 0 for width in sections):
            raise inexpressible
        if (conv, ssm) != _mamba_base_planes(params, sections):
            raise inexpressible
    return params
