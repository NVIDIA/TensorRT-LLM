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

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

import torch
import torch.distributed as dist
import torch.nn as nn


@dataclass(frozen=True)
class SplitSpec:
    """Describes how tensors are split across ranks for parallel VAE."""

    split_dim: Literal["height", "width"]
    input_dim: int
    conv3d_dim: int
    conv2d_dim: int
    attn_dim: int


class ParallelVAEResolutionError(ValueError):
    """A request extent cannot be split by its selected parallel VAE."""


class ParallelVAEBase(nn.Module):
    """nn.Module wrapper that parallelises a VAE across a process group.

    Subclasses implement ``_encode_impl`` / ``_decode_impl`` for their
    specific VAE family and override ``_parallelize_modules`` to swap
    internal layers (convolutions, attention, norm) with parallel variants.
    """

    def __init__(
        self,
        vae_backend: nn.Module,
        pg: dist.ProcessGroup,
        spec: SplitSpec,
        adj_groups: List[Optional[dist.ProcessGroup]],
    ) -> None:
        super().__init__()
        self.vae_backend = vae_backend
        self.pg = pg
        self.spec = spec
        self.rank = dist.get_rank(pg)
        self.world_size = dist.get_world_size(pg)
        self._adj_groups = adj_groups
        self._parallelize_modules()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, x: torch.Tensor, **kwargs) -> Any:
        return self._encode_impl(x, **kwargs)

    def decode(self, z: torch.Tensor, **kwargs) -> Any:
        return self._decode_impl(z, **kwargs)

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    def _encode_impl(self, x: torch.Tensor, **kwargs) -> Any:
        raise NotImplementedError

    def _decode_impl(self, z: torch.Tensor, **kwargs) -> Any:
        raise NotImplementedError

    def _parallelize_modules(self) -> None:
        """Replace internal layers with parallel variants.  Called at end of ``__init__``."""

    @staticmethod
    def make_spec(split_dim: Literal["height", "width"]) -> "SplitSpec":
        """Build a ``SplitSpec`` for the given split dimension.

        Every concrete subclass must override this.
        """
        raise NotImplementedError

    @staticmethod
    def validate_spatial_split(size: int, world_size: int, scale_factor: int) -> None:
        """Validate the pixel extent for both encoding and latent decoding."""
        if size <= 0:
            raise ValueError(f"Parallel VAE split extent {size} must be positive.")
        multiple = world_size * scale_factor
        if size % multiple != 0:
            raise ValueError(
                f"Parallel VAE split extent {size} must be divisible by {multiple} "
                f"(group size {world_size}, spatial compression {scale_factor})."
            )

    # ------------------------------------------------------------------
    # Attribute delegation
    # ------------------------------------------------------------------

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.vae_backend, name)

    # ------------------------------------------------------------------
    # Tensor helpers
    # ------------------------------------------------------------------

    def _split_tensor(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Chunk ``x`` along the input split dimension and return this rank's slice.

        Returns:
            (local_chunk, full_size) where *full_size* is the original extent
            along the split dim so callers can pass it to ``_gather_tensor``.
        """
        dim = self.spec.input_dim
        full_size = x.shape[dim]
        if full_size % self.world_size != 0:
            raise ValueError(
                f"Dim {dim} (size {full_size}) not divisible by world_size {self.world_size}"
            )
        return x.chunk(self.world_size, dim=dim)[self.rank], full_size

    def _gather_tensor(self, x_local: torch.Tensor) -> torch.Tensor:
        """All-gather ``x_local`` along the input split dimension."""
        dim = self.spec.input_dim
        gathered = [torch.empty_like(x_local) for _ in range(self.world_size)]
        dist.all_gather(gathered, x_local, group=self.pg)
        return torch.cat(gathered, dim=dim)

    # ------------------------------------------------------------------
    # Module-replacement helper
    # ------------------------------------------------------------------

    @staticmethod
    def _replace_module(root: nn.Module, target_name: str, new_module: nn.Module):
        """Replace a named submodule inside *root* in-place."""
        attrs = target_name.split(".")
        parent = root
        for attr in attrs[:-1]:
            parent = getattr(parent, attr)
        setattr(parent, attrs[-1], new_module)


class ParallelVAEFactory:
    """Factory that maps VAE classes to their parallel wrappers via lazy imports.

    The mapping is keyed by the fully-qualified VAE class name
    (``module.ClassName``) so the parallel implementation module is only
    imported when actually needed -- no side-effect imports required.
    """

    # "vae_module.VaeClass" -> (parallel_module, parallel_class)
    _LAZY_REGISTRY: Dict[str, Tuple[str, str]] = {
        "diffusers.models.autoencoders.autoencoder_kl_wan.AutoencoderKLWan": (
            "tensorrt_llm._torch.visual_gen.models.wan.parallel_vae",
            "ParallelVAE_Wan",
        ),
        "tensorrt_llm._torch.visual_gen.models.wan.wan_vae.WanVAE": (
            "tensorrt_llm._torch.visual_gen.models.wan.parallel_vae",
            "ParallelVAE_TrtllmWan",
        ),
        "tensorrt_llm._torch.visual_gen.models.wan.wino_vae.WinoVae": (
            "tensorrt_llm._torch.visual_gen.models.wan.parallel_wino_vae",
            "ParallelWinoVae",
        ),
    }

    @classmethod
    def supports(cls, vae_type: type) -> bool:
        """Return True if a parallel wrapper is registered for ``vae_type``.

        Pure capability check — deterministic and identical on every rank, so
        callers can use it to make globally-consistent decisions (e.g. whether
        parallel-VAE decode mode is active across the world).
        """
        return cls._resolve(vae_type) is not None

    @classmethod
    def from_vae(
        cls,
        vae: nn.Module,
        split_dim: Literal["height", "width"],
        pg: dist.ProcessGroup,
        adj_groups: List[Optional[dist.ProcessGroup]],
    ) -> ParallelVAEBase:
        parallel_cls = cls._resolve(type(vae))
        if parallel_cls is None:
            raise ValueError(
                f"No parallel VAE registered for {type(vae).__name__}. "
                f"Known VAE types: {list(cls._LAZY_REGISTRY.keys())}"
            )
        spec = parallel_cls.make_spec(split_dim)
        return parallel_cls(vae, pg, spec, adj_groups)

    @classmethod
    def validate_resolution(
        cls,
        vae: nn.Module,
        height: int,
        width: int,
        split_dim: Literal["height", "width"],
        world_size: int,
        *,
        latent: bool = False,
    ) -> None:
        """Apply the selected VAE's pixel or latent split constraint on every rank."""
        parallel_cls = type(vae) if isinstance(vae, ParallelVAEBase) else cls._resolve(type(vae))
        if parallel_cls is not None:
            size = height if split_dim == "height" else width
            scale_factor = 1 if latent else vae.config.scale_factor_spatial
            try:
                parallel_cls.validate_spatial_split(size, world_size, scale_factor)
            except ValueError as exc:
                raise ParallelVAEResolutionError(str(exc)) from exc

    @classmethod
    def _resolve(cls, vae_type: type) -> Type[ParallelVAEBase] | None:
        """Walk the MRO of *vae_type* and return the first matching parallel class."""
        import importlib

        for klass in vae_type.__mro__:
            key = f"{klass.__module__}.{klass.__qualname__}"
            if key in cls._LAZY_REGISTRY:
                mod_path, cls_name = cls._LAZY_REGISTRY[key]
                mod = importlib.import_module(mod_path)
                return getattr(mod, cls_name)
        return None
