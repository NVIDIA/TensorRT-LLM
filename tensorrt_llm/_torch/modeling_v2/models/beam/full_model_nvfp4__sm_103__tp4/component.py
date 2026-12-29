# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Beam NVFP4-expert checkpoint-layout component / sm_103 / tp4: packed experts and blocks.

Owned by the routed NVFP4 target (this directory); the full model (``model``) builds on it.
Constructed on its own it is a component, not a target: a caller on each of four ranks
constructs this class with the checkpoint's configuration and its rank's ``Mapping`` (attention
TP4, MoE TP4/EP1, PP1), loads a caller-supplied ModelOpt NVFP4 checkpoint directory into the
rank's slices, and runs representative computations. It does not run a full-depth forward,
prefill/decode loop or sampler.

This is the BF16 layout component (``component_bf16``) with NVFP4 expert
storage and execution. Everything outside the routed experts -- ownership, the embedding,
attention on TRTLLM attention and KVCacheManagerV2 metadata, the dense feed-forward, the
replicated FP32 router with its diagnostic-mode all-rank agreement check, dispatch/combine, the
norms, depth residuals and head -- uses that component's code on
the checkpoint's BF16/FP32 tensors copied byte for byte. The experts stay packed:

    storage   each sparse layer stores up and gate together in FC1, in that order.
              Each projection has separate scalar scales. The expert ID indexes the packed
              E2M1 codes ``[256, rows, K/2]`` u8 and E4M3 block scales in the GEMM's 128x4
              swizzled order ``[256, rows * K/16]`` u8 (the rank's slice, see ``layout``), and
              ``input_scale``, ``weight_scale_2``, ``g = 1/input_scale``, ``alpha =
              input_scale * weight_scale_2`` ``[256]`` fp32
    compute   Compatible layers use device-side grouped NVFP4 dispatch. Layers with independent
              expert input scales retain per-expert execution. Both paths combine weighted
              BF16 routes in ascending expert order and reduce the rank partials once in FP32.

Loading streams bounded tiles straight into that storage and is a transaction: metadata
(config.json, hf_quant_config.json, every index/header entry) is validated against the whole
model and expert scales are checked for dispatch compatibility before any storage changes.
The component is usable only after every rank loaded every selected tensor. Packed codes,
block scales and derived scalars are all registered parameters.
"""

from __future__ import annotations

import hashlib
from typing import Mapping, Optional

import torch
from torch import nn

from .. import dispatch_combine
from .._tp4.component_bf16 import BeamCheckpointLayoutBf16Sm103Tp4, LoadError, _attr, capturing
from . import expert as nvfp4_expert
from . import routed_experts
from .layout import (
    PROJECTIONS,
    QuantSpec,
    TensorSpec,
    check_partition,
    check_recipe,
    read_quant_config,
    stored_entries,
    swizzled_numel,
    tensor_specs,
)
from .loader import (
    CheckpointFormatError,
    SafetensorsCatalog,
    TileReader,
    check_block_scales,
    read_packed_into,
    read_scalars,
    validate,
)

#: Bank fields of one projection kind of one sparse layer.
BANK_FIELDS = ("weight", "weight_scale", "input_scale", "weight_scale_2", "g", "alpha")
_KINDS = tuple(p.removesuffix("_proj") for p in PROJECTIONS)

FC1_KINDS = ("up", "gate")


def _supports_grouped_scales(scales: Mapping[str, Mapping[str, torch.Tensor]]) -> bool:
    """The grouped kernel shares its input scales across experts and FC1 alpha across gate/up.

    The loader calls this on the stored CPU FP32 values, after validating they are positive
    and finite. Independently calibrated experts retain their original per-expert scales.
    """
    gate, up, down = (scales[kind] for kind in ("gate", "up", "down"))
    return (
        torch.equal(gate["input_scale"], up["input_scale"])
        and torch.equal(gate["weight_scale_2"], up["weight_scale_2"])
        and bool((gate["input_scale"] == gate["input_scale"][0]).all())
        and bool((down["input_scale"] == down["input_scale"][0]).all())
    )


class BeamCheckpointLayoutNvfp4Sm103Tp4(BeamCheckpointLayoutBf16Sm103Tp4):
    """Rank-local real-checkpoint weights of the Beam model with packed NVFP4 experts.

    ``config`` is the checkpoint's config.json (a mapping); ``mapping`` this rank's
    ``tensorrt_llm.mapping.Mapping`` with world size 4, TP4, PP1, MoE TP4/EP1; ``layers`` the
    logical layers to hold (default all 52; the embedding, final norm and head are always
    held); ``max_tokens`` the most tokens one call accepts (default ``MAX_TOKENS``).
    Construction allocates uninitialized rank-local storage on the current CUDA device and
    validates the configuration and layout; it reads no checkpoint data.
    """

    require_grouped_experts: bool = False

    _tensor_specs = staticmethod(tensor_specs)
    _check_partition = staticmethod(check_partition)

    def _allocate_storage(self) -> None:
        self.bank_names: list = []
        self.expert_names: list = []
        experts = self.config["num_experts"]
        packed_shapes = {}
        for spec in self.specs.values():
            if isinstance(spec, QuantSpec):
                self.expert_names.append(spec.name)
                if spec.bank in self.bank_names:
                    continue
                rows, half = spec.local_packed_shape(self.rank)
                _, scale_cols = spec.local_scale_shape(self.rank)
                scale_bytes = swizzled_numel(rows, scale_cols)
                fc1 = spec.proj.removesuffix("_proj") in FC1_KINDS
                packed = f"layers.{spec.layer}.experts.fc1" if fc1 else spec.bank
                count = len(FC1_KINDS) if fc1 else 1
                if packed in packed_shapes:
                    if packed_shapes[packed] != (rows, half, scale_bytes):
                        raise ValueError(f"layer {spec.layer}: gate and up slices differ in shape")
                else:
                    packed_shapes[packed] = (rows, half, scale_bytes)
                    for field, shape in (
                        ("weight", (experts, count * rows, half)),
                        ("weight_scale", (experts, count * scale_bytes)),
                    ):
                        data = torch.empty(shape, dtype=torch.uint8, device=self.device)
                        self.register_parameter(
                            _attr(f"{packed}.{field}"), nn.Parameter(data, requires_grad=False)
                        )
                for field in BANK_FIELDS[2:]:
                    data = torch.empty(experts, dtype=torch.float32, device=self.device)
                    self.register_parameter(
                        _attr(f"{spec.bank}.{field}"), nn.Parameter(data, requires_grad=False)
                    )
                self.bank_names.append(spec.bank)
                continue
            dtype = torch.bfloat16 if spec.effective_dtype == "BF16" else torch.float32
            param = nn.Parameter(
                torch.empty(spec.local_shape(self.rank), dtype=dtype, device=self.device),
                requires_grad=False,
            )
            self.register_parameter(_attr(spec.name), param)
        #: Per sparse layer, per global expert: gate and up input scales bitwise equal.
        self._shared_fc1: dict = {}
        self._grouped_layers: set[int] = set()

    # ------------------------------------------------------------------ storage

    def tensor(self, name: str) -> torch.Tensor:
        """The rank-local storage of higher-precision tensor ``name``."""
        spec = self.specs[name]
        if isinstance(spec, QuantSpec):
            raise ValueError(
                f"{name} is an NVFP4 expert projection; use expert_bank() for packed weights and scales"
            )
        return getattr(self, _attr(name))

    def bank(self, bank: str, field: str = "weight") -> torch.Tensor:
        """Return an expert bank or a projection view into the packed FC1 parameter."""
        if field not in BANK_FIELDS:
            raise ValueError(f"unknown bank field {field!r}; expected one of {BANK_FIELDS}")
        if field in ("weight", "weight_scale"):
            stem, kind = bank.rsplit(".", 1)
            if kind in FC1_KINDS:
                fused = getattr(self, _attr(f"{stem}.fc1.{field}"))
                return fused.chunk(len(FC1_KINDS), dim=1)[FC1_KINDS.index(kind)]
        return getattr(self, _attr(f"{bank}.{field}"))

    def _check_sparse_layer(self, layer: int) -> None:
        self._check_usable(layer)
        if not self.schedule.is_sparse(layer):
            raise ValueError(f"layer {layer} has a dense feed-forward")

    def expert_bank(self, layer: int) -> dict:
        """Return one view per projection for per-expert dispatch."""
        self._check_sparse_layer(layer)
        return {
            kind: {f: self.bank(f"layers.{layer}.experts.{kind}", f) for f in BANK_FIELDS}
            for kind in _KINDS
        }

    def expert_operands(self, layer: int) -> routed_experts.ExpertOperands:
        """Read the current parameters directly, including after a storage replacement."""
        self._check_sparse_layer(layer)
        base = f"layers.{layer}.experts."
        fc1 = self.bank(base + "fc1")
        down = self.bank(base + "down")
        return routed_experts.ExpertOperands(
            fc1_weight=fc1.view(torch.int64),
            fc1_block_scales=self.bank(base + "fc1", "weight_scale")
            .view(*fc1.shape[:2], -1)
            .view(torch.int32),
            fc1_alpha=self.bank(base + "gate", "alpha"),
            fc1_input_scale_inv=self.bank(base + "gate", "g")[0],
            fc2_weight=down.view(torch.int64),
            fc2_block_scales=self.bank(base + "down", "weight_scale")
            .view(*down.shape[:2], -1)
            .view(torch.int32),
            fc2_alpha=self.bank(base + "down", "alpha"),
            fc2_input_scale_inv=self.bank(base + "down", "g"),
        )

    # ------------------------------------------------------------------ loading

    def _load_expert(self, catalog, reader, spec: QuantSpec, digest) -> dict:
        dim, p0, p1 = spec.packed_interval(self.rank)
        _, s0, s1 = spec.scale_interval(self.rank)
        if dim == 0:
            rows, packed_cols, scale_cols = (p0, p1), None, None
        else:
            rows, packed_cols, scale_cols = (0, spec.shape[0]), (p0, p1), (s0, s1)
        packed = self.bank(spec.bank, "weight")[spec.expert]
        read_packed_into(
            catalog, reader, spec.name + ".weight", rows, packed_cols, packed, digest=digest
        )
        linear = torch.empty(
            spec.local_scale_shape(self.rank), dtype=torch.uint8, device=self.device
        )
        read_packed_into(
            catalog, reader, spec.name + ".weight_scale", rows, scale_cols, linear, digest=digest
        )
        check_block_scales(spec.name + ".weight_scale", linear)
        swizzled = torch.ops.trtllm.block_scale_interleave(linear).reshape(-1)
        dst = self.bank(spec.bank, "weight_scale")[spec.expert]
        if swizzled.numel() != dst.numel():
            raise CheckpointFormatError(
                f"{spec.name}: swizzled scales hold {swizzled.numel()} bytes, storage {dst.numel()}"
            )
        dst.copy_(swizzled)
        torch.cuda.current_stream(self.device).synchronize()
        return {
            "interval": list(spec.interval(self.rank)),
            "packed_interval": [dim, p0, p1],
            "scale_interval": [dim, s0, s1],
            "local_packed_shape": list(packed.shape),
            "local_scale_shape": list(linear.shape),
            "bank": spec.bank,
            "slot": spec.expert,
            "source_sha256": digest.hexdigest() if digest is not None else None,
        }

    def _read_layer_scales(
        self, catalog: SafetensorsCatalog, reader: TileReader, layer: int
    ) -> tuple[dict, bool]:
        experts = [s for s in self.specs.values() if isinstance(s, QuantSpec) and s.layer == layer]
        names = [s.name + suffix for s in experts for suffix in (".input_scale", ".weight_scale_2")]
        values = read_scalars(catalog, reader, names)
        bad = [n for n, v in values.items() if not (v > 0.0 and v != float("inf"))]
        if bad:
            raise CheckpointFormatError(f"non-finite or non-positive scalars: {bad[:4]}")
        n_experts = self.config["num_experts"]
        stored = {}
        for kind in _KINDS:
            prefix = [f"model.layers.{layer}.mlp.experts.{e}.{kind}_proj" for e in range(n_experts)]
            stored[kind] = {
                field: torch.tensor(
                    [values[f"{p}.{field}"] for p in prefix], dtype=torch.float32, device="cpu"
                )
                for field in ("input_scale", "weight_scale_2")
            }
        # MV2-EXCEPTION(routing): only the checkpoint tensors reveal whether the grouped
        # kernel can share scales. Reject incompatible graphs before loading bulk weights.
        grouped = _supports_grouped_scales(stored)
        if self.require_grouped_experts and not grouped:
            raise CheckpointFormatError(
                f"Beam layer {layer} needs per-expert scales; disable decode CUDA graphs "
                "to run this checkpoint with eager expert dispatch"
            )
        return stored, grouped

    def _load_scalars(self, layer: int, stored: dict, grouped: bool) -> dict:
        for kind, fields in stored.items():
            s, w2 = fields["input_scale"], fields["weight_scale_2"]
            bank = f"layers.{layer}.experts.{kind}"
            for field, value in (
                ("input_scale", s),
                ("weight_scale_2", w2),
                ("g", torch.ones_like(s) / s),
                ("alpha", s * w2),
            ):
                self.bank(bank, field).copy_(value)
        shared = (stored["gate"]["input_scale"] == stored["up"]["input_scale"]).tolist()
        self._shared_fc1[layer] = shared
        if grouped:
            self._grouped_layers.add(layer)
        return {
            "scalars": sum(t.numel() for fields in stored.values() for t in fields.values()),
            "gate_up_input_scales_shared": sum(shared),
            "grouped_dispatch": grouped,
        }

    def _validate_catalog(
        self, checkpoint_dir: str, catalog: SafetensorsCatalog, stored: dict
    ) -> dict:
        full = tensor_specs(self.config)
        recipe = check_recipe(read_quant_config(checkpoint_dir, stored), full)
        validate(catalog, stored_entries(full), complete=True)
        return {
            "recipe": recipe,
            "contract": dict(nvfp4_expert.CONTRACT),
            "grouped_contract": dict(routed_experts.CONTRACT),
            "expert_projections": len(self.expert_names),
        }

    def _reset_loaded_state(self) -> None:
        self._shared_fc1 = {}
        self._grouped_layers = set()

    @staticmethod
    def _entry_name(spec: TensorSpec | QuantSpec) -> str:
        return spec.name + ".weight" if isinstance(spec, QuantSpec) else spec.name

    def _load_tensor(
        self,
        catalog: SafetensorsCatalog,
        reader: TileReader,
        spec: TensorSpec | QuantSpec,
        digest: Optional["hashlib._Hash"],
    ) -> dict:
        if isinstance(spec, QuantSpec):
            return self._load_expert(catalog, reader, spec, digest)
        record = super()._load_tensor(catalog, reader, spec, digest)
        # Packed expert ownership is recorded by _load_expert; dense tensors are unbanked.
        record.pop("bank")
        record.pop("slot")
        return record

    def _read_expert_scales(self, catalog: SafetensorsCatalog, reader: TileReader) -> dict:
        return {
            layer: self._read_layer_scales(catalog, reader, layer)
            for layer in self.layers
            if self.schedule.is_sparse(layer)
        }

    def _load_extra(self, scales: dict) -> dict:
        return {
            "scalars": {layer: self._load_scalars(layer, *data) for layer, data in scales.items()}
        }

    # ------------------------------------------------------------------ computations

    @torch.no_grad()
    def moe(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        """Normalized input ``[T, hidden]`` -> MoE output after the one all-reduce.

        The replicated FP32 router, the diagnostic-mode all-rank agreement on its input, ids
        and weights are the BF16 component's. Grouped and per-expert dispatch both use
        this rank's packed weights and stored scales. The rank partials are
        reduced once, in FP32, then rounded to BF16.
        """
        routing = self.route(layer, h)
        ids, weights = routing["ids"], routing["weights"]
        if self.diagnostics:
            self._digests_agree((h, ids, weights))
        if layer in self._grouped_layers:
            local = routed_experts.nvfp4_routed_experts(
                h,
                ids,
                weights,
                self.expert_operands(layer),
                tune_max_rows=routed_experts.EXPERTS_PER_TOKEN * self.max_tokens,
            )
        else:
            if capturing():
                raise RuntimeError(
                    f"Beam layer {layer} has independently calibrated expert scales and requires eager dispatch"
                )
            bank = self.expert_bank(layer)
            shared = self._shared_fc1[layer]

            def provider(expert_id: int, rows: torch.Tensor) -> torch.Tensor:
                return nvfp4_expert.nvfp4_swiglu_expert(rows, bank, expert_id, shared[expert_id])

            local = dispatch_combine.dispatch_and_combine(h, ids, weights, provider)
        # The four BF16 rank partials are summed once in FP32 and the sum is rounded once.
        out = self.all_reduce(local.float()).to(torch.bfloat16)
        return out


__all__ = [
    "BANK_FIELDS",
    "BeamCheckpointLayoutNvfp4Sm103Tp4",
    "LoadError",
]
