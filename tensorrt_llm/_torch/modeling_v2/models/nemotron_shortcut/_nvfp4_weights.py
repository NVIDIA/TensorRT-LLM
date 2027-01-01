# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load a mixed ModelOpt recipe using logical, rank-local decoder windows."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modules.linear import _fp8_per_tensor_uses_cute_dsl_sm107

from .expert_placement import reject_online_reload
from .manifest import (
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
from .ops.gemm.fp8_preq import cublas_fp8_aligned


def _nvfp4_draft_experts() -> bool:
    """Return True when load-time BF16->NVFP4 draft expert conversion is permitted."""
    return os.environ.get("FORCE_DETERMINISTIC", "0") != "1"


@dataclass
class Projection:
    name: str
    source: str
    algorithm: str
    shape: tuple
    # Source and destination windows in uncompressed matrix coordinates.
    windows: list
    quantize_from_bf16: bool = False

    @property
    def is_bank(self) -> bool:
        return len(self.shape) == 3

    def is_replicated_tp_part(self, tp_size: int, heads_kv_global: int) -> bool:
        """Check the source windows of one part, not the combined projection."""
        if tp_size <= 1 or self.is_bank:
            return False
        if self.windows and all(src is None for src, _ in self.windows):
            return True
        # Adjacent ranks can share a KV head even when Q has a distinct window per rank.
        return heads_kv_global < tp_size and self.source.endswith(
            (".k_proj.weight", ".v_proj.weight")
        )

    @property
    def suffixes(self) -> tuple[str, ...]:
        if self.algorithm == "BF16" or self.quantize_from_bf16:
            return ("weight",)
        if self.algorithm == "NVFP4":
            return ("weight", "weight_scale", "input_scale", "weight_scale_2")
        return ("weight", "weight_scale", "input_scale")

    def declare(
        self, weights: dict[str, torch.nn.Parameter], P: Callable[..., torch.nn.Parameter]
    ) -> None:
        if self.algorithm == "BF16":
            weights[self.name] = P(*self.shape)
            return
        self.check_shape()
        *bank, rows, cols = self.shape
        if self.algorithm == "FP8":
            weights[self.name + "_input_scale"] = P(1, dtype=torch.float32)
            weights[self.name] = P(rows, cols, dtype=torch.float8_e4m3fn)
            weights[self.name + "_weight_scale"] = P(1, dtype=torch.float32)
            return
        # The grouped kernel addresses 128x4-swizzled 16-value scale blocks.
        padded = (rows + 127) // 128 * 128
        weights[self.name] = P(*bank, padded, cols // 2, dtype=torch.uint8)
        weights[self.name + "_weight_scale"] = P(*bank, padded * (cols // 16), dtype=torch.uint8)
        if self.is_bank:
            # Store derived per-slot calibration so online migration moves them with each expert.
            weights[self.name + "_inv_input_scale"] = P(*bank, dtype=torch.float32)
            weights[self.name + "_alpha"] = P(*bank, dtype=torch.float32)
        else:
            weights[self.name + "_input_scale"] = P(1, dtype=torch.float32)
            weights[self.name + "_weight_scale_2"] = P(1, dtype=torch.float32)

    def check_shape(self) -> None:
        """Validate packing dimensions before any parameter allocation."""
        # Every dense projection must also serve prefill outside the low-M MMA range.
        if self.algorithm == "FP8" and not cublas_fp8_aligned(*self.shape[-2:]):
            raise ValueError(f"{self.source}: local FP8 rows and columns must be divisible by 16")
        if self.algorithm == "NVFP4" and self.shape[-1] % 64:
            raise ValueError(
                f"{self.source}: local NVFP4 K={self.shape[-1]} must divide into 64-value tiles"
            )

    def view(
        self,
        w: Mapping[str, torch.nn.Parameter],
        *,
        fp8_cls: Any,
        nvfp4_cls: Any,
    ) -> Any:
        if self.algorithm == "BF16":
            return w[self.name]
        block = w[self.name + "_weight_scale"]
        if self.algorithm == "FP8":
            return fp8_cls(w[self.name], w[self.name + "_input_scale"], block)
        if self.is_bank:
            inv_scale = w[self.name + "_inv_input_scale"]
            return nvfp4_cls(
                w[self.name],
                block,
                inv_scale,
                w[self.name + "_alpha"],
                self.shape[-2],
                uniform_input_scale=bool((inv_scale == inv_scale[0]).all()),
            )
        scale = w[self.name + "_input_scale"]
        return nvfp4_cls(
            w[self.name],
            block,
            scale.reciprocal(),
            scale * w[self.name + "_weight_scale_2"],
            self.shape[-2],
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
    *,
    allow_draft_quant: bool = False,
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
        # The mixed export stores unquantized draft experts one tensor per expert.
        ((key, windows),) = sources.items()
        # Explicit draft_moe_dtype='nvfp4' quantizes excluded BF16 MTP banks at load time:
        # cuts draft weight traffic and enables fused NVFP4 MoE, but reuses trunk activation
        # scales so draft logits and acceptance length can shift (target verification stays exact).
        if allow_draft_quant and name.startswith("mtp_") and _nvfp4_draft_experts():
            return [Projection(name, key, "NVFP4", shape, windows, quantize_from_bf16=True)]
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


def plan_weights(
    model_config: Any, *, sm107: bool = False
) -> tuple[dict, dict, dict[str, list[Projection]]]:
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
    # LMHead pads a COLUMN shard. Attention DP starts with a replicated head.
    vocab = model_config.pretrained_config.vocab_size
    local_vocab = -(-vocab // layout.tp_size)
    if not cublas_fp8_aligned(local_vocab, layout.hidden):
        if not (
            sm107
            and local_vocab % 8 == 0
            and layout.hidden % 16 == 0
            and _fp8_per_tensor_uses_cute_dsl_sm107()
        ):
            raise ValueError("lm_head: local FP8 shape is not aligned for the selected backend")
    # Keep checkpoint-native BF16 draft experts under 'auto'; convert only for explicit 'nvfp4'.
    lb = getattr(model_config, "moe_load_balancer", None)
    online_eplb = lb is not None and getattr(lb, "layer_updates_per_iter", 0) > 0
    spec = getattr(model_config, "spec_config", None)
    quantize_draft_moe = getattr(spec, "draft_moe_dtype", "auto") == "nvfp4"
    if quantize_draft_moe and (online_eplb or not _nvfp4_draft_experts()):
        raise ValueError(
            "draft_moe_dtype='nvfp4' requires online EPLB and FORCE_DETERMINISTIC to be off"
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
            allow_draft_quant=quantize_draft_moe,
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
    # The checkpoint stores zero-dimensional scales. A lazy safetensors
    # slice accepts an empty index tuple for a scalar, whereas [:] is invalid.
    copy_checked(target.reshape(()), weights[key][()], key)


def _read_scalar(weights: Mapping[str, Any], key: str, device: torch.device) -> torch.Tensor:
    out = torch.empty((), dtype=torch.float32, device=device)
    _copy_scalar(weights, key, out)
    return out


def _read_nvfp4_bank_plane(
    part: Projection,
    suffix: str,
    expert: int,
    weights: Mapping[str, Any],
    padded_rows: int,
    device: torch.device,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, cols = part.shape[-2:]
    ((window, _),) = part.windows
    win = window[1:] or (slice(None),)
    module = part.module(expert)
    if suffix == "":
        key = module + ".weight"
        matrix = (
            torch.empty((padded_rows, cols // 2), dtype=torch.uint8, device=device)
            if out is None
            else out
        )
        matrix[rows:].zero_()
        copy_checked(matrix[:rows], weights[key][block_columns(win, 2)], key)
        return matrix
    if suffix == "weight_scale":
        key = module + ".weight_scale"
        linear = torch.zeros((padded_rows, cols // 16), dtype=torch.uint8, device=device)
        copy_checked(
            linear[:rows].view(torch.float8_e4m3fn), weights[key][block_columns(win, 16)], key
        )
        # MV2-EXCEPTION(op): keep load-only scale packing beside its sharding windows;
        # test_expert_calibration_and_weighted_fc2_across_ep certifies the calibrated
        # expert bank against an independent per-expert oracle.
        return torch.ops.trtllm.block_scale_interleave(linear).reshape(-1).view(torch.uint8)
    inp = _read_scalar(weights, module + ".input_scale", device)
    if suffix == "inv_input_scale":
        return inp.reciprocal()
    if suffix == "alpha":
        return inp * _read_scalar(weights, module + ".weight_scale_2", device)
    raise ValueError(f"Unexpected expert slot plane suffix: {suffix}")


def _load_projection(
    part: Projection, w: Mapping[str, torch.nn.Parameter], weights: Mapping[str, Any]
) -> None:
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
        rows, cols = part.shape[-2:]
        if part.is_bank and nvfp4:
            padded_rows = weight.shape[0]
            _read_nvfp4_bank_plane(
                part, "", expert, weights, padded_rows, weight.device, out=weight
            )
            for suffix in ("weight_scale", "inv_input_scale", "alpha"):
                w[f"{name}_{suffix}"][i].copy_(
                    _read_nvfp4_bank_plane(
                        part, suffix, expert, weights, padded_rows, weight.device
                    )
                )
            continue
        scale = w[name + "_weight_scale"]
        inp_scale = w[name + "_input_scale"][i]
        _copy_scalar(weights, module + ".input_scale", inp_scale)
        if nvfp4:
            _copy_scalar(weights, module + ".weight_scale_2", w[name + "_weight_scale_2"][i])
            # Assemble GDP's discontiguous head windows before swizzling.
            linear = torch.empty(
                (weight.shape[0], cols // 16), device=weight.device, dtype=torch.uint8
            )
            linear[rows:].zero_()
            weight[rows:].zero_()
        else:
            _copy_scalar(weights, module + ".weight_scale", scale)
        for win, dst in windows:
            win = win or (slice(None),)
            dest = dst[0] if dst else slice(0, rows)
            key = module + ".weight"
            copy_checked(weight[dest], weights[key][block_columns(win, 2 if nvfp4 else 1)], key)
            if nvfp4:
                key = module + ".weight_scale"
                source = weights[key][block_columns(win, 16)]
                copy_checked(linear[dest].view(torch.float8_e4m3fn), source, key)
        if nvfp4:
            # MV2-EXCEPTION(op): keep load-only scale packing beside its sharding windows;
            # test_separate_attention_scales_and_padded_segmented_projection certifies
            # the calibrated projection against an independent dequantized oracle.
            swizzled = torch.ops.trtllm.block_scale_interleave(linear)
            scale.copy_(swizzled.reshape(-1).view(torch.uint8))


def _trunk_scalar(w: Mapping[str, torch.nn.Parameter], suffix: str, default: float) -> float:
    scales = [
        w[k].reshape(-1)[0]
        for k in w
        if k.endswith(suffix) and not k.startswith("mtp_") and w[k].numel() > 0
    ]
    if not scales:
        return default
    return float(torch.stack(scales).float().median().item())


def _load_bf16_bank_as_nvfp4(
    part: Projection,
    w: Mapping[str, torch.nn.Parameter],
    weights: Mapping[str, Any],
    inv_input_scale: float,
) -> None:
    ((window, _),) = part.windows
    local = expert_ids(window[0])
    windows = [(window[1:], None)]
    name = part.name
    rows, cols = part.shape[-2:]
    padded = w[name].shape[-2]
    device = w[name].device
    w[name + "_inv_input_scale"].fill_(inv_input_scale)
    inp_scale = 1.0 / inv_input_scale
    buf = torch.zeros((padded, cols), device=device, dtype=torch.bfloat16)
    for i, expert in enumerate(local):
        key = part.module(expert) + ".weight"
        load_unquantized(buf[:rows], [(key, src, dst, None) for src, dst in windows], weights)
        ws2 = buf[:rows].abs().amax().float().clamp_min(1e-12) / (6.0 * 448.0)
        w[name + "_alpha"][i].copy_(ws2 * inp_scale)
        packed, scales = fp4_quantize(buf, ws2.reciprocal().reshape(1), 16, False, True)
        w[name][i].copy_(packed)
        w[name + "_weight_scale"][i].copy_(scales.reshape(-1).view(torch.uint8))


def _read_host_expert_plane(
    name: str,
    expert: int,
    parts: Mapping[str, Projection],
    slot_weights: Mapping[str, torch.nn.Parameter],
    weights: Mapping[str, Any],
) -> torch.Tensor:
    if name in ("up", "down"):
        part = parts[name]
        if part.algorithm == "BF16":
            ((window, _),) = part.windows
            return weights[part.module(expert) + ".weight"][window[1:] or (slice(None),)]
        return _read_nvfp4_bank_plane(
            part, "", expert, weights, slot_weights[name].shape[-2], torch.device("cpu")
        )
    plane, suffix = name.split("_", 1)
    return _read_nvfp4_bank_plane(
        parts[plane],
        suffix,
        expert,
        weights,
        slot_weights[plane].shape[-2],
        slot_weights[name].device,
    )


def _all_logical_input_scales_uniform(
    part: Projection, num_experts: int, weights: Mapping[str, Any]
) -> bool:
    """Check whether every logical expert shares one input scale."""
    if num_experts == 0:
        return True
    first = _read_scalar(weights, part.module(0) + ".input_scale", torch.device("cpu")).reciprocal()
    if not bool((first == first).item()):
        return False
    for expert in range(1, num_experts):
        inv = _read_scalar(
            weights, part.module(expert) + ".input_scale", torch.device("cpu")
        ).reciprocal()
        if not bool((inv == first).item()):
            return False
    return True


def _share_experts(core: Any, weights: Mapping[str, Any]) -> None:
    """Share this rank's host copies of routed experts in slot layout for online EPLB."""
    for prefix, eplb in core.expert_placements.items():
        if not eplb.online:
            continue
        slot_weights = core.slot_weights(prefix)
        parts = {plane: core.projections[f"{prefix}experts_{plane}"][0] for plane in ("up", "down")}
        eplb.share_experts(
            slot_weights,
            partial(
                _read_host_expert_plane,
                parts=parts,
                slot_weights=slot_weights,
                weights=weights,
            ),
        )
        core.eplb_host_copies.add(prefix)
        for plane in ("up", "down"):
            name = f"{prefix}experts_{plane}"
            part = core.projections[name][0]
            if part.algorithm == "NVFP4":
                core.uniform_expert_scales[name] = _all_logical_input_scales_uniform(
                    part, core.num_experts, weights
                )


def _kv_scale_keys(
    entries: Sequence[tuple[Any, ...]], weights: Mapping[str, Any], *, required: bool
) -> tuple[str, ...]:
    # Cache calibration can be present even when the K/V projection weights are excluded.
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
    # The checkpoint dictionary describes every rank. Validate the full set of
    # expert keys without ever opening an off-rank expert.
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


@torch.no_grad()
def load(model: Any, weights: Mapping[str, Any]) -> None:
    core = model.model
    reject_online_reload(core)
    check_expert_bank_formats(core.projections)
    kv_scale_keys = _check_keys(core, weights)
    deferred_bf16: list[Projection] = []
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
                if part.quantize_from_bf16:
                    deferred_bf16.append(part)
                else:
                    _load_projection(part, core.w, weights)
            continue
        load_unquantized(core.w[name], entries, weights)
    for part in deferred_bf16:
        suffix = (
            "_experts_down_inv_input_scale"
            if part.name.endswith("_experts_down")
            else "_experts_up_inv_input_scale"
        )
        _load_bf16_bank_as_nvfp4(part, core.w, weights, _trunk_scalar(core.w, suffix, 6.0 * 448.0))
    _share_experts(core, weights)

    head = model.lm_head
    if head.weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "The mixed-precision decoder requires the native calibrated FP8 output head"
        )
    if getattr(head, "dep_sharded", False):
        width = head.weight.shape[0]
        if width * core.dp_size != core.w["embed"].shape[0]:
            raise ValueError("The vocabulary must divide evenly across output-head ranks")
        start = core.dp_rank * width
        copy_checked(
            head.weight, weights["lm_head.weight"][start : start + width], "lm_head.weight"
        )
    else:
        load_unquantized(head.weight, output_head_entry(core, head.weight), weights)
    _copy_scalar(weights, "lm_head.input_scale", head.input_scale)
    _copy_scalar(weights, "lm_head.weight_scale", head.weight_scale)
    head.inv_input_scale.copy_(head.input_scale.reciprocal())
    head.kv_scales.fill_(1)
    head.inv_kv_scales.fill_(1)
    if head.weight.is_cuda:
        torch.cuda.current_stream(head.weight.device).synchronize()
