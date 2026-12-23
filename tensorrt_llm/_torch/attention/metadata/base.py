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
"""Attention metadata version selection and the v2 registry and base class."""

from __future__ import annotations

import os
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
)

import torch

if TYPE_CHECKING:
    from .batch_inputs import BatchInputs, MetadataConfig

ATTENTION_METADATA_VERSION_ENV = "TRTLLM_ATTENTION_METADATA_VERSION"

TMetadata = TypeVar("TMetadata", bound="Metadata")


def attention_metadata_version() -> Literal["v1", "v2"]:
    """Read TRTLLM_ATTENTION_METADATA_VERSION, defaulting to v1 when unset or blank."""
    version = os.environ.get(ATTENTION_METADATA_VERSION_ENV, "").strip().lower() or "v1"
    if version not in ("v1", "v2"):
        raise ValueError(f"{ATTENTION_METADATA_VERSION_ENV} must be 'v1' or 'v2', got {version!r}")
    return version


class UnsupportedMetadataConfiguration(NotImplementedError):
    """A configuration unsupported by attention metadata v2."""

    def __init__(self, what: str):
        super().__init__(
            f"{ATTENTION_METADATA_VERSION_ENV}=v2 does not support {what}. "
            f"Unset {ATTENTION_METADATA_VERSION_ENV} to use v1."
        )


class _Registry:
    """The metadata built for one step: type -> instance, in prepare order."""

    __slots__ = ("by_type", "ordered", "field_owners", "private_holders", "sealed")

    def __init__(self) -> None:
        self.by_type: Dict[type, "Metadata"] = {}
        self.ordered: List["Metadata"] = []
        # Public field name -> the metadata that holds it.
        self.field_owners: Dict[str, "Metadata"] = {}
        # Underscore-prefixed name -> the metadata a read of it resolved to.
        self.private_holders: Dict[str, "Metadata"] = {}
        # Set once every metadata is constructed. Until then a second owner of
        # a field name is a declaration error.
        self.sealed = False

    def add(self, metadata: "Metadata") -> None:
        self.ordered.append(metadata)
        mro = type(metadata).__mro__
        classes = mro[: mro.index(Metadata)]
        # A base several attached metadata derive from is the interface of
        # that family: each of them may define its names, and a read of one
        # resolves to the first.
        family_names = {
            name
            for cls in classes
            if self.by_type.get(cls, metadata) is not metadata
            for name in vars(cls)
        }
        for cls in classes:
            if self.by_type.setdefault(cls, metadata) is not metadata:
                continue
            for name in vars(cls):
                if name[0] != "_" and name not in _BASE_NAMES and name not in family_names:
                    self.claim(name, metadata)

    def claim(self, name: str, metadata: "Metadata", fills: bool = False) -> "Metadata":
        """The owner of field ``name``: ``metadata`` unless another holds it.

        With ``fills``, ``metadata`` assigns the field rather than defining
        it, which it may do to a field of a metadata it requires.
        """
        owner = self.field_owners.setdefault(name, metadata)
        if owner is metadata or self.sealed:
            return owner
        if not (fills and _requires(type(metadata), type(owner))):
            raise TypeError(
                f"attention metadata field {name!r} is defined by both "
                f"{type(owner).__name__} and {type(metadata).__name__}; "
                "public field names must be unique across the attached metadata"
            )
        return owner

    def holder_of(self, name: str) -> Optional["Metadata"]:
        """The metadata a read of ``name`` resolves to, or None."""
        if name[0] != "_":
            return self.field_owners.get(name)
        holder = self.private_holders.get(name)
        if holder is None:
            for metadata in self.ordered:
                if name in vars(metadata) or hasattr(type(metadata), name):
                    holder = self.private_holders[name] = metadata
                    break
        return holder


class Metadata:
    """One attention feature's metadata.

    A subclass owns its fields, creates them in ``__init__`` and fills them in
    ``prepare``. ``requires`` names the metadata it depends on; they are
    constructed and prepared first.

    The public fields of every attached metadata read and assign through any
    of them: ``metadata.field`` reaches the metadata that owns ``field``. A
    public field name therefore has one owner among the attached metadata.
    A name with a leading underscore belongs to the instance it is assigned
    on; a read of one that the instance lacks resolves to the first attached
    metadata that holds it.
    """

    requires: ClassVar[Tuple[Type["Metadata"], ...]] = ()
    # This metadata builds further metadata from the attached types, so it is
    # constructed last.
    builds_metadata: ClassVar[bool] = False

    def __init__(self, registry: _Registry, config: "MetadataConfig") -> None:
        self._registry = registry
        # All attached metadata share the configuration without claiming the field.
        object.__setattr__(self, "config", config)

    def __getattr__(self, name: str):
        # Reached only when this metadata does not hold ``name`` itself.
        registry = self.__dict__.get("_registry")
        if registry is not None:
            holder = registry.field_owners.get(name)
            if holder is None and name.startswith("_") and not name.startswith("__"):
                holder = registry.holder_of(name)
            if holder is not None and holder is not self:
                return getattr(holder, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}, "
            "and no attached metadata defines it"
        )

    def __setattr__(self, name: str, value) -> None:
        if name[0] != "_":
            owner = self._registry.claim(name, self, fills=True)
            if owner is not self:
                object.__setattr__(owner, name, value)
                return
        object.__setattr__(self, name, value)

    def get_metadata(self, metadata_type: Type[TMetadata]) -> Optional[TMetadata]:
        """The attached instance of ``metadata_type`` or of a subclass, or None."""
        return self._registry.by_type.get(metadata_type)

    def prepare(self, inputs: "BatchInputs") -> None:
        """Fill this metadata's fields for the step ``inputs`` describes."""

    def prepare_all(self, inputs: "BatchInputs") -> None:
        """Prepare every attached metadata for one step, dependencies first."""
        for metadata in self._registry.ordered:
            metadata.prepare(inputs)

    def init_cuda_graph_metadata(self, graph_metadata: "Metadata") -> None:
        """Set up graph_metadata, this metadata's counterpart of a CUDA graph batch size.

        Called once on every attached metadata by the core's
        create_cuda_graph_metadata, after the graph metadata are constructed.
        """

    def init_cuda_graph_metadata_all(self, graph_metadata: Metadata) -> None:
        """Initialize each feature in the graph registry in dependency order."""
        for metadata in self._registry.ordered:
            counterpart = graph_metadata.get_metadata(type(metadata))
            assert counterpart is not None
            metadata.init_cuda_graph_metadata(counterpart)

    def attached_types(self) -> List[Type["Metadata"]]:
        """The concrete types attached alongside this metadata, in prepare order."""
        return [type(metadata) for metadata in self._registry.ordered]

    @staticmethod
    def get_empty(
        buffers,
        tensor_shape: Sequence[int],
        dtype: torch.dtype,
        cache_name: str,
        capture_graph: bool = False,
    ) -> torch.Tensor:
        """An uninitialized device buffer from the CUDA graph buffer pool, or a new one without a pool."""
        # Imported here: the backend interface imports the sparse parameter modules.
        from ..backends.interface import AttentionMetadata

        return AttentionMetadata.get_empty(
            buffers,
            list(tensor_shape),
            dtype=dtype,
            cache_name=cache_name,
            capture_graph=capture_graph,
        )

    def get_buffer(self, shape: Sequence[int], dtype: torch.dtype, name: str) -> torch.Tensor:
        """A zero-filled device buffer whose address a CUDA graph may capture."""
        # Imported here: the backend interface imports the sparse parameter modules.
        from ..backends.interface import AttentionMetadata

        buffer = AttentionMetadata.get_empty(
            self.config.cuda_graph_buffers,
            list(shape),
            dtype=dtype,
            cache_name=self.config.buffer_name_prefix + name,
            capture_graph=self.config.is_cuda_graph,
        )
        if self.config.cuda_graph_buffers is not None:
            # The CUDA graph buffer pool hands out uninitialized memory. A step
            # writes only the rows it uses, and prefix sums only past their
            # first element, so start from the zeros an unpooled buffer has.
            buffer.zero_()
        return buffer


# Names every metadata has; they are not fields of one feature.
_BASE_NAMES = frozenset(name for name in vars(Metadata) if name[0] != "_") | {"config"}


def build_metadata(metadata_types: Sequence[Type[Metadata]], config: "MetadataConfig") -> Metadata:
    """Construct ``metadata_types`` and what they require.

    Returns:
        The instance of ``metadata_types[0]``; the fields of the others read
        through it, and ``get_metadata`` returns the others themselves.

    Raises:
        TypeError: Two of the metadata define the same public field.
    """
    registry = _Registry()

    def construct(metadata_type: Type[Metadata]) -> None:
        if metadata_type in registry.by_type:
            return
        for required_type in metadata_type.requires:
            construct(required_type)
        registry.add(metadata_type(registry, config))

    # Most-derived types first: a subclass stands in for the base it derives
    # from. A metadata that builds further metadata from the attached types
    # comes last.
    for metadata_type in sorted(
        metadata_types, key=lambda cls: (cls.builds_metadata, -len(cls.__mro__))
    ):
        construct(metadata_type)
    registry.sealed = True
    # Dependencies first; the sort is stable, so equals keep construction order.
    registry.ordered.sort(key=lambda metadata: _depth(metadata, registry.by_type))
    return registry.by_type[metadata_types[0]]


def _requires(metadata_type: Type[Metadata], required_type: Type[Metadata]) -> bool:
    """Whether ``metadata_type`` requires ``required_type``, directly or through others."""
    return any(
        issubclass(required_type, required) or _requires(required, required_type)
        for required in metadata_type.requires
    )


def _depth(metadata: Metadata, by_type: Dict[type, Metadata]) -> int:
    """Length of the longest ``requires`` chain below ``metadata``."""

    def depth(metadata_type: Type[Metadata]) -> int:
        return 1 + max(
            (depth(type(by_type[required])) for required in metadata_type.requires),
            default=0,
        )

    return depth(type(metadata))
