# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load a mixed ModelOpt NVFP4/FP8/BF16 recipe into W4A16 and FP8 shards for SM90.

An NVFP4 shard takes the linear layout, or the Marlin layout when the ModelCore selects it.
A dense Marlin shard whose steps with few tokens run the TC kernel of
``ops/gemm/nvfp4_sm90_tc_dense.py`` also keeps a linear copy, which that kernel reads.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from tensorrt_llm.math_utils import pad_up

from ..manifest import (
    WeightLayout,
    block_columns,
    build_manifest,
    check_checkpoint_keys,
    copy_checked,
    excluded_prefixes,
    expert_ids,
    load_unquantized,
    output_head_entry,
)
from ..ops.gemm.nvfp4_marlin import (
    _MOE_MAX_LOCAL_EXPERTS,
    repack_marlin_expert_slice,
    repack_marlin_linear,
)
from ..ops.gemm.nvfp4_w4a16 import nvfp4_dequant_fits_int32
from .ops import Fp8Projection, Nvfp4MarlinExpertBank, Nvfp4MarlinProjection, Nvfp4W4A16Projection

# Tile multiples of the Marlin NVFP4 kernels along N and K. A dense projection pads to
# them. An expert bank keeps its logical shape because the MoE op runs every expert at
# the bank's N and K, so the bank must already meet them.
_MARLIN_N_ALIGN = 128
_MARLIN_K_ALIGN = 64
#: Suffix of the parameter names of the linear copy of a dense Marlin part.
LINEAR_COPY_SUFFIX = "_tc_linear"


@dataclass
class Projection:
    name: str
    source: str
    algorithm: str
    shape: tuple
    windows: list

    @property
    def is_bank(self) -> bool:
        return len(self.shape) == 3

    @property
    def suffixes(self) -> tuple[str, ...]:
        if self.algorithm == "BF16":
            return ("weight",)
        if self.algorithm == "NVFP4":
            return ("weight", "weight_scale", "input_scale", "weight_scale_2")
        return ("weight", "weight_scale", "input_scale")

    def marlin_eligible(self) -> bool:
        """Return whether this projection can take the Marlin layout.

        Only NVFP4 can. A dense projection always can: it pads N and K to the Marlin tile
        multiples, and `check_shape` already requires K % 16 == 0. An expert bank can when
        N % 128 == 0 and K % 64 == 0, and when it has at most `_MOE_MAX_LOCAL_EXPERTS` (991)
        local expert slots. The sort step of the Marlin MoE path accepts no more slots.
        """
        if self.algorithm != "NVFP4":
            return False
        if not self.is_bank:
            return True
        slots, rows, cols = self.shape
        return (
            slots <= _MOE_MAX_LOCAL_EXPERTS
            and rows % _MARLIN_N_ALIGN == 0
            and cols % _MARLIN_K_ALIGN == 0
        )

    def marlin_padding(self) -> tuple[int, int]:
        """Return (N, K) of a dense projection padded to the Marlin tile multiples."""
        rows, cols = self.shape[-2:]
        return pad_up(rows, _MARLIN_N_ALIGN), pad_up(cols, _MARLIN_K_ALIGN)

    def linear_copy(self) -> Projection:
        """Return this dense NVFP4 part under the parameter names of its linear copy.

        It declares, loads and views the linear layout from the same checkpoint tensors.
        """
        if self.algorithm != "NVFP4" or self.is_bank:
            raise ValueError(f"{self.source}: only a dense NVFP4 part has a linear copy")
        return replace(self, name=self.name + LINEAR_COPY_SUFFIX)

    def linear_bytes(self) -> int:
        """Return the bytes of the linear layout: E2M1 nibbles, E4M3 block scales, FP32 scale_2."""
        rows, cols = self.shape[-2:]
        return rows * (cols // 2 + cols // 16) + 4

    def declare(
        self,
        weights: dict[str, torch.nn.Parameter],
        P: Callable[..., torch.nn.Parameter],
        *,
        marlin: bool = False,
    ) -> None:
        if self.algorithm == "BF16":
            weights[self.name] = P(*self.shape)
            return
        self.check_shape()
        *bank, rows, cols = self.shape
        scalars = bank or [1]
        if self.algorithm == "FP8":
            weights[self.name] = P(rows, cols, dtype=torch.float8_e4m3fn)
            weights[self.name + "_input_scale"] = P(*scalars, dtype=torch.float32)
            weights[self.name + "_weight_scale"] = P(1, dtype=torch.float32)
            return
        if marlin:
            self._declare_marlin(weights, P)
            return
        # Keep packed E2M1 weights and E4M3 block scales in linear layout for W4A16 dequant.
        weights[self.name] = P(*bank, rows, cols // 2, dtype=torch.uint8)
        weights[self.name + "_weight_scale"] = P(*bank, rows, cols // 16, dtype=torch.uint8)
        weights[self.name + "_weight_scale_2"] = P(*scalars, dtype=torch.float32)

    def _declare_marlin(
        self, weights: dict[str, torch.nn.Parameter], P: Callable[..., torch.nn.Parameter]
    ) -> None:
        """Declare the layouts that `nvfp4_marlin.repack_marlin_*` produce and its ops read."""
        if not self.marlin_eligible():
            raise ValueError(f"{self.source}: shape {self.shape} cannot take the Marlin layout")
        *bank, rows, cols = self.shape
        if bank:
            # Per expert: int64 [K/16, N] weight words, int32 [K/16, N/4] S0E5M3 scale
            # bytes and a BF16 global scale.
            (experts,) = bank
            weights[self.name] = P(experts, cols // 16, rows, dtype=torch.int64)
            weights[self.name + "_weight_scale"] = P(
                experts, cols // 16, rows // 4, dtype=torch.int32
            )
            weights[self.name + "_weight_scale_2"] = P(experts, dtype=torch.bfloat16)
            return
        n_pad, k_pad = self.marlin_padding()
        weights[self.name] = P(k_pad // 16, n_pad * 2, dtype=torch.int32)
        weights[self.name + "_weight_scale"] = P(k_pad // 16, n_pad, dtype=torch.float8_e4m3fn)
        weights[self.name + "_weight_scale_2"] = P(1, dtype=torch.bfloat16)

    def check_shape(self) -> None:
        """Validate packing and GEMM alignment dimensions before any parameter allocation."""
        if self.algorithm == "NVFP4":
            if self.shape[-1] % 16:
                raise ValueError(
                    f"{self.source}: local NVFP4 K={self.shape[-1]} must divide into 16-value blocks"
                )
            experts = self.shape[0] if self.is_bank else None
            if not nvfp4_dequant_fits_int32(experts, self.shape[-2], self.shape[-1]):
                raise ValueError(
                    f"{self.source}: local NVFP4 shape {self.shape} exceeds int32 dequant addressing"
                )
        if self.algorithm == "FP8" and (self.shape[-2] % 16 or self.shape[-1] % 16):
            raise ValueError(
                f"{self.source}: local FP8 shape {self.shape[-2:]} must have rows and cols "
                "divisible by 16"
            )

    def view(self, w: Mapping[str, torch.nn.Parameter], *, marlin: bool = False) -> Any:
        if self.algorithm == "BF16":
            return w[self.name]
        if self.algorithm == "FP8":
            return Fp8Projection(
                w[self.name], w[self.name + "_input_scale"], w[self.name + "_weight_scale"]
            )
        if marlin:
            tensors = (
                w[self.name],
                w[self.name + "_weight_scale"],
                w[self.name + "_weight_scale_2"],
            )
            if self.is_bank:
                return Nvfp4MarlinExpertBank(*tensors)
            return Nvfp4MarlinProjection(*tensors, *self.shape, *self.marlin_padding())
        return Nvfp4W4A16Projection(
            w[self.name],
            w[self.name + "_weight_scale"],
            w[self.name + "_weight_scale_2"],
        )

    def module(self, expert: int | None = None) -> str:
        if not self.is_bank:
            return self.source.removesuffix(".weight")
        group, proj = self.source.rsplit(".", 1)
        return f"{group}.{expert}.{proj}"


def projection_parts(
    name: str,
    shape: tuple[int, ...],
    entries: Sequence[tuple[Any, ...]],
    recipe: Mapping[str, Any],
    is_excluded: Callable[[str], bool] | None = None,
) -> list[Projection]:
    """Separate Q/K/V and index Q/K because their calibrated scales can differ."""
    sources = {}
    for key, window, dest, _ in entries:
        sources.setdefault(key, []).append((window, dest))
    parts = []
    bank = len(shape) == 3
    excluded = {key for key in sources if is_excluded and is_excluded(key.removesuffix(".weight"))}
    if excluded:
        if len(excluded) != len(sources) or any(
            key.rsplit(".", 1)[0] in recipe for key in excluded
        ):
            raise ValueError(f"{name}: conflicting mixed-precision and exclusion rules")
        if not bank:
            return []
        ((key, windows),) = sources.items()
        return [Projection(name, key, "BF16", shape, windows)]

    for i, (key, windows) in enumerate(sources.items()):
        module = key.rsplit(".", 1)[0]
        config = recipe.get(module)
        if name.endswith("_router"):
            if config is not None:
                raise ValueError(f"{module}: routing requires a BF16 weight and FP32 logits")
            return []
        if config is None:
            raise ValueError(f"Missing ModelOpt projection recipe for {module}")
        algo = config.quant_algo
        if algo not in ("FP8", "NVFP4") or (bank and algo != "NVFP4"):
            raise ValueError(f"{module}: unsupported projection algorithm {algo}")
        if algo == "NVFP4" and config.group_size != 16:
            raise ValueError(f"{module}: NVFP4 requires group_size=16")
        part_name = name
        part_shape = shape
        if len(sources) > 1:
            ((window, dest),) = windows
            rows = dest[0].stop - dest[0].start
            part_name = f"{name}_{i}"
            part_shape = (rows, shape[-1])
            windows = [(window, None)]
        parts.append(Projection(part_name, key, algo, part_shape, windows))
    return parts


def check_expert_bank_formats(projections: Mapping[str, Sequence[Projection]]) -> None:
    """Require each MoE layer's up and down expert banks to use the same format."""
    for name, parts in projections.items():
        if not name.endswith("experts_up"):
            continue
        down_name = name.removesuffix("up") + "down"
        down_parts = projections.get(down_name)
        if not down_parts:
            continue
        up_algo, down_algo = parts[0].algorithm, down_parts[0].algorithm
        if up_algo != down_algo:
            raise ValueError(
                f"{name} ({up_algo}) and {down_name} ({down_algo}) must use the same format"
            )


def marlin_projection_names(
    projections: Mapping[str, Sequence[Projection]], *, banks: bool = True
) -> frozenset[str]:
    """Return the names of the parts that take the Marlin layout.

    Each dense part is chosen on its own. The up and down banks of one MoE layer feed one
    expert op, so the two are chosen together: both when both are eligible, else neither.
    With ``banks=False``, no expert bank takes the Marlin layout.
    """
    names = set()
    for name, parts in projections.items():
        names.update(part.name for part in parts if not part.is_bank and part.marlin_eligible())
        if not banks or not name.endswith("experts_up"):
            continue
        pair = [*parts, *projections.get(name.removesuffix("up") + "down", ())]
        if len(pair) == 2 and all(part.is_bank and part.marlin_eligible() for part in pair):
            names.update(part.name for part in pair)
    return frozenset(names)


def plan_weights(model_config: Any) -> tuple[dict, dict, dict[str, list[Projection]]]:
    """Validate the mixed recipe and local packing before allocating parameters."""
    layout = WeightLayout.from_config(model_config)
    manifest, shapes = build_manifest(layout), layout.matrix_shapes()
    recipe = model_config.quant_config_dict or {}
    head = recipe.get("lm_head")
    if (
        head is None
        or head.quant_algo != "FP8"
        or model_config.quant_config.is_module_excluded_from_quantization("lm_head")
    ):
        raise ValueError("The mixed-precision decoder requires a calibrated FP8 output head")
    local_vocab, rem = divmod(model_config.pretrained_config.vocab_size, layout.tp_size)
    if rem != 0 or local_vocab % 16 != 0 or layout.hidden % 16 != 0:
        raise ValueError(
            f"lm_head: local FP8 shape ({local_vocab}, {layout.hidden}) must divide evenly "
            "across TP and have rows and cols divisible by 16"
        )
    projections = {}
    used = {"lm_head"}
    for name, shape in shapes.items():
        parts = projection_parts(
            name,
            shape,
            manifest[name],
            recipe,
            model_config.quant_config.is_module_excluded_from_quantization,
        )
        if parts:
            projections[name] = parts
        for part in parts:
            part.check_shape()
            used.add(part.source.rsplit(".", 1)[0])
    check_expert_bank_formats(projections)
    ignored = excluded_prefixes(layout.mtp_enabled)
    extra = {key for key in recipe if not key.startswith(ignored)} - used
    if extra:
        raise ValueError(f"Unexpected ModelOpt text projection rules: {sorted(extra)[:8]}")
    return manifest, shapes, projections


def _copy_scalar(weights: Mapping[str, Any], key: str, target: torch.Tensor) -> None:
    copy_checked(target.reshape(()), weights[key][()], key)


def _load_projection(
    part: Projection,
    w: Mapping[str, torch.nn.Parameter],
    weights: Mapping[str, Any],
    *,
    marlin: bool = False,
) -> None:
    if marlin:
        _load_marlin_projection(part, w, weights)
        return
    if part.is_bank:
        ((window, _),) = part.windows
        local = expert_ids(window[0])
        windows = [(window[1:], None)]
    else:
        local = (None,)
        windows = part.windows
    for i, expert in enumerate(local):
        module = part.module(expert)
        name = part.name
        weight = w[name][i] if part.is_bank else w[name]
        if part.algorithm == "BF16":
            key = module + ".weight"
            load_unquantized(weight, [(key, src, dst, None) for src, dst in windows], weights)
            continue
        nvfp4 = part.algorithm == "NVFP4"
        rows = part.shape[-2]
        scale = w[name + "_weight_scale"][i] if part.is_bank else w[name + "_weight_scale"]
        if nvfp4:
            _copy_scalar(weights, module + ".weight_scale_2", w[name + "_weight_scale_2"][i])
        else:
            _copy_scalar(weights, module + ".input_scale", w[name + "_input_scale"][i])
            _copy_scalar(weights, module + ".weight_scale", scale)
        for win, dst in windows:
            win = win or (slice(None),)
            dest = dst[0] if dst else slice(0, rows)
            key = module + ".weight"
            copy_checked(weight[dest], weights[key][block_columns(win, 2 if nvfp4 else 1)], key)
            if nvfp4:
                key = module + ".weight_scale"
                source = weights[key][block_columns(win, 16)]
                copy_checked(scale[dest].view(torch.float8_e4m3fn), source, key)


def _load_marlin_projection(
    part: Projection, w: Mapping[str, torch.nn.Parameter], weights: Mapping[str, Any]
) -> None:
    """Gather each linear NVFP4 shard into a temporary on the parameter device, then repack it.

    The shard windows and EPLB slots are the same as for the linear layout. The temporaries
    hold one expert or one projection at a time.
    """
    if part.is_bank:
        ((window, _),) = part.windows
        local = expert_ids(window[0])
        windows = [(window[1:], None)]
    else:
        local = (None,)
        windows = part.windows
    name = part.name
    rows, cols = part.shape[-2:]
    device = w[name].device
    weight = torch.empty((rows, cols // 2), dtype=torch.uint8, device=device)
    scale = torch.empty((rows, cols // 16), dtype=torch.uint8, device=device)
    scale_2 = torch.empty((), dtype=torch.float32, device=device)
    for i, expert in enumerate(local):
        module = part.module(expert)
        _copy_scalar(weights, module + ".weight_scale_2", scale_2)
        for win, dst in windows:
            win = win or (slice(None),)
            dest = dst[0] if dst else slice(0, rows)
            key = module + ".weight"
            copy_checked(weight[dest], weights[key][block_columns(win, 2)], key)
            key = module + ".weight_scale"
            source = weights[key][block_columns(win, 16)]
            copy_checked(scale[dest].view(torch.float8_e4m3fn), source, key)
        targets = (w[name], w[name + "_weight_scale"], w[name + "_weight_scale_2"])
        if part.is_bank:
            packed = repack_marlin_expert_slice(weight, scale, scale_2)
            targets = tuple(target[i] for target in targets)
        else:
            packed = repack_marlin_linear(weight, scale, scale_2, *part.marlin_padding())
        for target, value in zip(targets, packed, strict=True):
            copy_checked(target, value, name)


def _check_marlin_global_scales(
    w: Mapping[str, torch.nn.Parameter], parts: Sequence[Projection]
) -> None:
    """Reject the Marlin parts whose packed global scales are not finite, with one device sync.

    The Marlin layout rounds weight_scale_2 to BF16 and multiplies it by 2^119. A finite
    weight_scale_2 of 512, for example, then gives Inf. The linear layout keeps the FP32
    weight_scale_2, so this check is for the Marlin layout only.
    """
    if not parts:
        return
    finite = torch.stack([torch.isfinite(w[part.name + "_weight_scale_2"]).all() for part in parts])
    bad = [part for part, ok in zip(parts, finite.tolist(), strict=True) if not ok]
    if bad:
        raise ValueError(
            f"{bad[0].source} ({bad[0].name}) and {len(bad) - 1} other Marlin parts: "
            "weight_scale_2 in BF16 times 2^119 is not finite. "
            "Set TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN=0 to load the linear W4A16 layout"
        )


def _kv_scale_keys(
    entries: Sequence[tuple[Any, ...]], weights: Mapping[str, Any], *, required: bool
) -> tuple[str, ...]:
    pair = tuple(
        entry[0].removesuffix(".weight") + f".{axis}_scale"
        for entry, axis in zip(entries[1:], ("k", "v"), strict=True)
    )
    if not required and not any(key in weights for key in pair):
        return ()
    for key in pair:
        if key not in weights:
            raise ValueError(f"Missing KV calibration: {key}")
    return pair


def _load_kv_scales(
    scales: torch.Tensor,
    inverse: torch.Tensor,
    keys: Sequence[str],
    weights: Mapping[str, Any],
) -> None:
    scales.fill_(1)
    for i, key in enumerate(keys, start=1):
        copy_checked(scales[i], weights[key][...].reshape(()), key)
    torch.reciprocal(scales, out=inverse)


def _check_keys(core: Any, weights: Mapping[str, Any]) -> dict[str, list[str]]:
    keys = {"lm_head." + k for k in ("weight", "weight_scale", "input_scale")}
    kv_scale_keys = {}
    for name, entries in core.weight_manifest.items():
        if name.endswith("_qkv"):
            required = core.nvfp4_kv and name != "mtp_qkv"
            kv_scale_keys[name] = _kv_scale_keys(entries, weights, required=required)
            keys.update(kv_scale_keys[name])
        if name not in core.projections:
            keys.update(key for key, *_ in entries)
            continue
        for part in core.projections[name]:
            experts = range(core.num_experts) if part.is_bank else (None,)
            for expert in experts:
                module = part.module(expert)
                keys.update(module + "." + suffix for suffix in part.suffixes)
    check_checkpoint_keys(weights, keys, mtp_enabled=core.mtp_enabled)
    return kv_scale_keys


@torch.no_grad()
def load(model: Any, weights: Mapping[str, Any]) -> None:
    core = model.model
    check_expert_bank_formats(core.projections)
    kv_scale_keys = _check_keys(core, weights)
    marlin_names = getattr(core, "marlin_names", frozenset())
    linear_copies = getattr(core, "tc_dense_copies", frozenset())
    marlin_parts = []
    for name, entries in core.weight_manifest.items():
        if core.nvfp4_kv and name in kv_scale_keys:
            prefix = name.removesuffix("qkv")
            _load_kv_scales(
                core.w[prefix + "kv_scales"],
                core.w[prefix + "inv_kv_scales"],
                kv_scale_keys[name],
                weights,
            )
        if name in core.projections:
            for part in core.projections[name]:
                marlin = part.name in marlin_names
                _load_projection(part, core.w, weights, marlin=marlin)
                if marlin:
                    marlin_parts.append(part)
                if part.name in linear_copies:
                    _load_projection(part.linear_copy(), core.w, weights)
            continue
        load_unquantized(core.w[name], entries, weights)
    _check_marlin_global_scales(core.w, marlin_parts)

    head = model.lm_head
    if head.weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "The mixed-precision decoder requires the native calibrated FP8 output head"
        )
    load_unquantized(head.weight, output_head_entry(core, head.weight), weights)
    _copy_scalar(weights, "lm_head.input_scale", head.input_scale)
    _copy_scalar(weights, "lm_head.weight_scale", head.weight_scale)
    head.inv_input_scale.copy_(head.input_scale.reciprocal())
    head.kv_scales.fill_(1)
    head.inv_kv_scales.fill_(1)
    if head.weight.is_cuda:
        torch.cuda.current_stream(head.weight.device).synchronize()
