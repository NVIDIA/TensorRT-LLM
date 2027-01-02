# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time conversions shared by DeepSeek V4.1 shared expert projections."""

import torch


def unpack_shared_scale_bytes(words: torch.Tensor) -> torch.Tensor:
    """View a DeepGEMM matrix of int32 words as four exponent bytes per word."""
    # An MN-major [rows, 1] tensor can be contiguous with stride (1, rows).
    # A dtype view still requires unit stride on the packed dimension.
    if words.stride(-1) != 1:
        words = words.clone(memory_format=torch.contiguous_format)
    return words.view(torch.uint8)


def ue8m0_codes(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exponent bytes and the exact representation mask for FP32 multipliers."""
    bits = values.contiguous().view(torch.int32)
    codes = ((bits >> 23) & 255).byte()
    # Integer comparisons distinguish the smallest scale from zero even with FTZ.
    exact = ((bits == (codes.int() << 23)) & (codes > 0) & (codes < 255)) | (bits == 0x00400000)
    return codes, exact


def decode_scales(scale: torch.Tensor) -> torch.Tensor:
    """Raw UE8M0 byte zero is 2**-127. A numeric zero multiplier means a zero tile."""
    if scale.element_size() == 1:
        scale = scale.view(torch.float8_e8m0fnu)
    values = scale.float()
    if not values.is_meta and not (torch.isfinite(values) & (values >= 0)).all():
        raise ValueError("Expected finite nonnegative shared expert scales")
    return values


def dequant_shared_block32(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode an E4M3 [rows, cols] matrix to BF16 with one scale per 32-by-32 block.

    One-byte carriers store UE8M0 bits. Wider tensors store numeric multipliers.
    """
    rows, cols = weight.shape
    if scale.shape != ((rows + 31) // 32, (cols + 31) // 32):
        raise ValueError("Expected one shared expert scale per 32x32 block")
    scales = decode_scales(scale).repeat_interleave(32, 0)[:rows].repeat_interleave(32, 1)[:, :cols]
    return (weight.float() * scales).bfloat16()


def _tile_scale(peaks: torch.Tensor) -> torch.Tensor:
    """Choose the multiplier before rounding the weights, including the smallest UE8M0 code."""
    if not peaks.is_meta and not torch.isfinite(peaks.bfloat16()).all():
        raise ValueError("Nonfinite shared expert tile")
    # FP64 avoids losing tiny nonzero peaks when dividing by the E4M3 maximum.
    target = torch.exp2(torch.ceil(torch.log2(peaks.double() / 448.0))).clamp_min(2.0**-127)
    return torch.where(peaks == 0, 1.0, target).float()


def _round_tiles(
    tiles: torch.Tensor, scales: torch.Tensor, rows: int, cols: int
) -> tuple[torch.Tensor, torch.Tensor]:
    rounded = tiles.to(torch.float8_e4m3fn)
    if not tiles.is_meta:
        peaks = rounded.float().abs().amax((1, 3)).double() * scales.double()
        if not torch.isfinite(peaks.bfloat16()).all():
            raise ValueError("Nonfinite rounded shared expert tile")
    return rounded.reshape(scales.size(0) * tiles.size(1), -1)[:rows, :cols].contiguous(), scales


def requantize_shared_rows128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same UE8M0 floor to the SM120 per-row layout."""
    rows, cols = weight.shape
    blocks = weight.float().reshape(rows, 1, cols // 128, 128)
    scales = _tile_scale(blocks.abs().amax((1, 3)))
    return _round_tiles(blocks / scales[:, None, :, None], scales, rows, cols)


def _tiles(weight: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    padded = torch.nn.functional.pad(weight.float(), (0, -cols % 128, 0, -rows % 128))
    return padded.reshape((rows + 127) // 128, 128, (cols + 127) // 128, 128)


def requantize_shared_block128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize once, over the full projection before sharding or padding the decode piece."""
    tiles = _tiles(weight)
    scales = _tile_scale(tiles.abs().amax((1, 3)))
    return _round_tiles(tiles / scales[:, None, :, None], scales, *weight.shape)


def prepare_shared_tiles(
    weight: torch.Tensor, scale: torch.Tensor, *, normalize: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize K128 pairs only after both weight and scale buckets have arrived."""
    if weight.is_meta:
        return weight, scale
    if scale.dtype != torch.float32:
        raise ValueError("Expected FP32 shared expert tile multipliers")
    scale = decode_scales(scale)
    return _prepare_blocks(weight, _tiles(weight), scale, normalize)


def _prepare_blocks(
    weight: torch.Tensor, tiles: torch.Tensor, scale: torch.Tensor, normalize: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    if scale.shape != (tiles.size(0), tiles.size(2)):
        raise ValueError("Expected one shared expert scale per 128x128 block")
    peaks = tiles.abs().amax((1, 3)).double() * scale.double()
    if not normalize:
        if not torch.isfinite(peaks.bfloat16()).all():
            raise ValueError("Nonfinite shared expert tile")
        return weight, scale
    target = _tile_scale(peaks)
    # Rounded log2 alone would accept the FP32 neighbors of exact powers.
    _, exact = ue8m0_codes(scale)
    if exact.all():
        return weight, scale
    target = torch.where(exact, scale, target)
    ratio = scale.double() / target.double()
    return _round_tiles((tiles.double() * ratio[:, None, :, None]).float(), target, *weight.shape)


def _global_amax(weight, rows: int) -> torch.Tensor:
    """Read lazy projections in bounded strips. Keep one peak per checkpoint tile."""
    peaks = []
    for start in range(0, rows, 1024):
        strip = weight[start : min(start + 1024, rows)]
        if strip.dtype != torch.float8_e4m3fn:
            raise ValueError("Expected E4M3 shared expert weights")
        # Signless E4M3 codes sort by magnitude, including NaN at 0x7f.
        # Reduce bytes before conversion to avoid a full FP32 checkpoint copy.
        codes = strip.view(torch.uint8) & 127
        n, k = codes.shape
        if n % 128 or k % 128:
            codes = torch.nn.functional.pad(codes, (0, -k % 128, 0, -n % 128))
        peaks.append(codes.reshape((n + 127) // 128, 128, -1, 128).amax((1, 3)))
    return torch.cat(peaks).view(torch.float8_e4m3fn).float().cpu()


class SharedExpertRefit:
    """Keep a projection's live tensors in place while checkpoint buckets arrive."""

    def __init__(self, fused: bool, shape: tuple[int, int] | None = None) -> None:
        self.names = ("gate", "up") if fused else ("down",)
        self.shape = shape
        self.loaded = False
        self.pending: dict[str, dict[str, torch.Tensor]] = {}

    def stage(self, module, groups: list[dict]) -> None:
        """Retain owned shards and compact validation grids across checkpoint buckets."""
        for name, group in zip(self.names, groups, strict=True):
            shard = name if len(self.names) > 1 else None
            for key in ("weight_scale_inv", "weight_scale", "weight", "input_scale"):
                if key not in group or (key == "input_scale" and shard is not None):
                    continue
                pair = self.pending.setdefault(name, {})
                if key == "weight_scale" and "weight_scale_inv" in pair:
                    continue
                tensor = group[key]
                if key == "input_scale":
                    value = tensor if isinstance(tensor, torch.Tensor) else tensor[...]
                    pair[key] = value.detach().to(device="cpu", copy=True)
                    continue
                scale = key != "weight"
                shape = tuple(
                    tensor.shape if isinstance(tensor, torch.Tensor) else tensor.get_shape()
                )
                # ModelOpt also writes [N, 1, K, 1]. Inspect lazy slices before loading data.
                wrapped = scale and len(shape) == 4 and shape[1] == shape[3] == 1
                if wrapped:
                    shape = shape[::2]
                if self.shape is not None:
                    expected = tuple((n + 127) // 128 for n in self.shape) if scale else self.shape
                    if shape != expected:
                        raise ValueError(
                            f"Invalid global shared expert {name} {key} shape: expected {expected}, got {shape}"
                        )
                if scale:
                    # Validate the whole grid on every owner. A reserved byte or NaN on
                    # a peer's shard must also stop this rank before it commits a refit.
                    if wrapped:
                        tensor = tensor[:, 0, :, 0]
                    elif not isinstance(tensor, torch.Tensor):
                        tensor = tensor[:]
                    tensor = decode_scales(tensor)
                if self.shape is not None and module.tp_size > 1:
                    if scale:
                        pair["global_scale"] = tensor.detach().to(device="cpu", copy=True)
                    else:
                        pair["global_amax"] = _global_amax(tensor, shape[0])
                part = module.load_shard(tensor, scale_span=128 if scale else None, name=shard)
                pair[key] = part.detach().to(device="cpu", copy=True)
                if key == "weight_scale_inv":
                    pair.pop("weight_scale", None)

    def prepare(self, module, *, cold: bool = False) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Validate all pairs before copying. Cold transforms run after the fusion decision."""
        from tensorrt_llm.quantization.utils.fp8_utils import (
            transform_k128_scales_to_cutedsl_mxfp8_layout,
            transform_sf_into_required_layout,
        )

        updates = []
        if not self.loaded and self.pending.keys() != set(self.names):
            raise ValueError("The first shared expert refit requires all gate, up and down weights")
        for name, pair in self.pending.items():
            if "input_scale" in pair:
                value = pair["input_scale"].to(dtype=module.input_scale.dtype)
                updates.extend(((module.input_scale, value), (module.inv_input_scale, 1.0 / value)))
                if self.loaded and len(pair) == 1:
                    continue
            source = pair.get("weight_scale_inv", pair.get("weight_scale"))
            if "weight" not in pair or source is None:
                raise ValueError(f"Incomplete shared expert {name} weight and scale pair")
            start, rows = (
                module.fused_weight_shard_indices_mapping[name]
                if len(self.names) > 1
                else (0, module.weight.shape[0])
            )
            cols = module.weight.shape[1]
            if pair["weight"].shape != (rows, cols) or pair["weight"].dtype != module.weight.dtype:
                raise ValueError(f"Invalid shared expert {name} weight layout")
            # A transformed FP32 buffer is numeric unless FC12 explicitly
            # requests rounded multipliers. Packed buffers always need UE8M0.
            live = module.weight_scale
            normalize = not cold and (
                live.dtype != torch.float32 or getattr(module, "round_block_scales_to_ue8m0", False)
            )
            if "global_amax" in pair:
                from .linear import (
                    _fp8_block_scales_uses_cute_dsl_sm107,
                    _fp8_block_scales_uses_deep_gemm_layout,
                )

                # All owners must reject the same bad pair before writing or entering
                # post-load collectives. E4M3 rounding is monotonic, so the maximum
                # also bounds every value after the layout transform.
                peak = pair["global_amax"]
                will_round = (
                    normalize
                    or getattr(module, "round_block_scales_to_ue8m0", False)
                    or _fp8_block_scales_uses_cute_dsl_sm107(module)
                    or _fp8_block_scales_uses_deep_gemm_layout(module)
                )
                _prepare_blocks(peak, peak[:, None, :, None], pair["global_scale"], will_round)
            weight, scale = prepare_shared_tiles(pair["weight"], source, normalize=normalize)
            updates.append((module.weight[start : start + rows], weight))
            blocks = slice(start // 128, (start + rows + 127) // 128)
            cache = getattr(module, "weight_scale_block128", None)
            if cache is not None:
                updates.append((cache[blocks], scale))
            if live.dtype == torch.float32:
                updates.append((live[blocks], scale))
            elif live.dtype == torch.int32:
                packed = transform_sf_into_required_layout(
                    scale.to(live.device), mn=rows, k=cols, recipe=(1, 128, 128), is_sfa=False
                )
                updates.append((live[start : start + rows], packed))
            elif live.dtype == torch.uint8:
                packed = transform_k128_scales_to_cutedsl_mxfp8_layout(
                    scale.to(live.device), mn=rows, k=cols
                )
                updates.append(
                    (live.view(-1, cols // 32)[start : start + rows].view(-1), packed.view(-1))
                )
            else:
                raise ValueError("Unsupported shared expert refit scale layout")
        for dst, src in updates:
            if dst.shape != src.shape or dst.dtype != src.dtype:
                raise ValueError("Refit changed the shared expert projection layout")
        return updates

    def load_initial(self, module, groups: list[dict]) -> None:
        """Certify the baseline only after every half was validated and copied."""
        try:
            self.stage(module, groups)
            updates = self.prepare(module, cold=True)
            with torch.inference_mode():
                for dst, src in updates:
                    dst.copy_(src)
            self.loaded = True
        finally:
            self.pending.clear()


def finish_shared_refit(
    model: torch.nn.Module, *, abort: bool = False, require_loaded: bool = False
) -> None:
    """Validate all changed projections before the first write to a captured buffer."""
    projections = [
        (module, state)
        for module in model.modules()
        if isinstance((state := getattr(module, "shared_expert_refit", None)), SharedExpertRefit)
    ]
    try:
        if abort or (not require_loaded and not any(state.pending for _, state in projections)):
            return
        updates = [update for module, state in projections for update in state.prepare(module)]
        with torch.inference_mode():
            for dst, src in updates:
                dst.copy_(src)
        for module, state in projections:
            if state.pending:
                state.loaded = True
                if module.weight_scale.dtype != torch.float32 or getattr(
                    module, "round_block_scales_to_ue8m0", False
                ):
                    module._weights_transformed = True
                module._output_slice_cache = None
    finally:
        for _, state in projections:
            state.pending.clear()
