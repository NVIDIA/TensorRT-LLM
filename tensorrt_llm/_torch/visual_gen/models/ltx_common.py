# SPDX-FileCopyrightText: Copyright (c) 2025-2026 Lightricks Ltd.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Shared LTX-family checkpoint loading and original/merged weight ownership."""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import safetensors.torch
import torch
from safetensors import SafetensorError

from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod
from tensorrt_llm._torch.visual_gen.checkpoints.prefetch import prefetch_files_to_host_cache
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.quantization.ops import (
    quantize_fp8_blockwise,
    quantize_fp8_rowwise,
    quantize_nvfp4,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.utils.fp8_utils import (
    align,
    inverse_transform_sf,
    resmooth_to_fp8_e8m0,
    transform_sf_into_required_layout,
)

if TYPE_CHECKING:
    from .ltx2.ltx2_core.upsampler import LatentUpsampler


_LTX2_PREFETCHED_SAFETENSORS: set[str] = set()


def find_safetensors_files(directory: str) -> list[str]:
    """Return a single safetensors file or the sorted shards in a directory."""
    path = Path(directory)
    if path.is_file() and path.suffix == ".safetensors":
        return [str(path)]
    return [str(file) for file in sorted(path.glob("*.safetensors"))]


def prefetch_ltx_safetensors_files(file_names: list[str]) -> bool:
    """Warm the host page cache for LTX checkpoints across local ranks."""
    return prefetch_files_to_host_cache(
        file_names,
        description="LTX-2 checkpoint",
        prefetched_paths=_LTX2_PREFETCHED_SAFETENSORS,
        ignore_errors=True,
    )


class LTXTwoStageMixin(BasePipeline):
    """Validate global exclusions using each model's own refinement schedule."""

    _stage_2_sigmas: list[float] | tuple[float, ...]

    def _validate_quant_ignore_steps(self, num_steps: int) -> None:
        if not self._quant_ignore_step_offset:
            num_steps += len(self._stage_2_sigmas) - 1
        super()._validate_quant_ignore_steps(num_steps)


def read_spatial_upsampler_config(checkpoint: str, *, strict: bool) -> dict[str, Any]:
    """Read the upsampler configuration without loading weights.

    Args:
        checkpoint: First safetensors shard in sorted order.
        strict: Require a JSON object when the checkpoint specifies a configuration.
    """
    with safetensors.torch.safe_open(checkpoint, framework="pt") as handle:
        metadata = handle.metadata()
    if not metadata or "config" not in metadata:
        return {}
    config = json.loads(metadata["config"])
    if strict and not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in upsampler config: {checkpoint}")
    return config


def load_spatial_upsampler(
    path: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    strict: bool = False,
) -> "LatentUpsampler":
    """Load a spatial upsampler from a safetensors checkpoint.

    Args:
        path: Checkpoint file or directory of shards.
        device: Device for the loaded upsampler.
        dtype: Floating-point dtype for the upsampler weights.
        strict: Reject invalid metadata and duplicate, missing, or unexpected weight keys.
    """
    from .ltx2.ltx2_core.upsampler import LatentUpsamplerConfigurator

    sft_paths = find_safetensors_files(path)
    if not sft_paths:
        raise ValueError(f"No safetensors files found at {path}")
    prefetch_ltx_safetensors_files(sft_paths)

    try:
        config = read_spatial_upsampler_config(sft_paths[0], strict=strict)
    except (OSError, json.JSONDecodeError, SafetensorError) as exc:
        if strict:
            raise
        logger.warning(f"Using default upsampler metadata for {path}: {exc}")
        config = {}

    upsampler = LatentUpsamplerConfigurator.from_config(config)
    state_dict: Dict[str, torch.Tensor] = {}
    for checkpoint in sft_paths:
        with safetensors.torch.safe_open(checkpoint, framework="pt") as handle:
            for key in handle.keys():
                if strict and key in state_dict:
                    raise ValueError(f"Duplicate upsampler key {key!r} in shard {checkpoint}")
                state_dict[key] = handle.get_tensor(key)

    missing, unexpected = upsampler.load_state_dict(state_dict, strict=strict)
    if missing:
        logger.warning(f"Upsampler missing keys ({len(missing)}): {missing[:5]}")
    return upsampler.to(device=device, dtype=dtype)


_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


# LTX-2 peaks at about 75 GiB in BF16 and 108 GiB with a BF16 weight snapshot.
# Reserve additional memory for the LTX-2 per-request fallback.
_BF16_WEIGHTS_SNAPSHOT_FREE_MEMORY_THRESHOLD_GIB = 115.0


_QKV_SUFFIXES = (".to_q", ".to_k", ".to_v")


def _get_free_gpu_memory_gib(
    device: Optional[Union[torch.device, str, int]] = None,
) -> Optional[float]:
    """Return free memory on the requested CUDA device, or ``None`` if unavailable."""
    if not torch.cuda.is_available():
        return None

    try:
        free_bytes, _ = torch.cuda.mem_get_info(device=device)
    except (RuntimeError, OSError) as exc:
        logger.warning(
            f"Unable to query CUDA free memory for BF16 weight snapshots on device {device}: {exc}"
        )
        return None

    return free_bytes / (1024**3)


def _should_save_bf16_weights(
    device: Optional[Union[torch.device, str, int]] = None,
    preload_free_gib: Optional[float] = None,
    threshold_gib: float = _BF16_WEIGHTS_SNAPSHOT_FREE_MEMORY_THRESHOLD_GIB,
) -> bool:
    free_gib = preload_free_gib
    source = "pre-load"
    if free_gib is None:
        free_gib = _get_free_gpu_memory_gib(device=device)
        source = "current"

    if free_gib is None:
        logger.debug("BF16 weight snapshots disabled: CUDA free memory is unavailable")
        return False

    save_state = free_gib > threshold_gib
    relation = ">" if save_state else "<="
    logger.debug(
        f"BF16 weight snapshots {'enabled' if save_state else 'disabled'} "
        f"on device {device}: {source} free GPU memory {free_gib:.2f} GiB "
        f"{relation} {threshold_gib:.2f} GiB threshold"
    )
    return save_state


def _map_lora_param_name(base_name: str, strip_prefixes: List[str]) -> str:
    param_name = base_name
    for prefix in strip_prefixes:
        if param_name.startswith(prefix):
            param_name = param_name[len(prefix) :]
            break

    # Apply the same key remapping as LTXModel.load_weights() so LoRA delta
    # keys match TRT-LLM parameter names.
    for ff_prefix in (".ff.", ".audio_ff."):
        if ff_prefix + "net.0.proj" in param_name:
            param_name = param_name.replace(ff_prefix + "net.0.proj", ff_prefix + "up_proj")
        elif ff_prefix + "net.2" in param_name:
            param_name = param_name.replace(ff_prefix + "net.2", ff_prefix + "down_proj")
    param_name = param_name.replace(".q_norm.", ".norm_q.")
    param_name = param_name.replace(".k_norm.", ".norm_k.")
    return param_name


def _has_lora_target(param_name: str, model_params: set[str]) -> bool:
    if param_name in model_params or f"{param_name}.weight" in model_params:
        return True

    for suffix in _QKV_SUFFIXES:
        if param_name.endswith(suffix):
            attn_prefix = param_name[: -len(suffix)]
            return f"{attn_prefix}.qkv_proj.weight" in model_params
    return False


def load_lora_deltas(
    lora_path: str,
    transformer: torch.nn.Module,
    transformer_prefix: str = "model.diffusion_model.",
    strength: float = 1.0,
    strict: bool = False,
) -> Dict[str, torch.Tensor]:
    """Load LoRA weights and pre-compute parameter deltas.

    Supports two LoRA key layouts:
      * ``<prefix><param_name>.lora_A.weight`` / ``.lora_B.weight``
      * ``<prefix><param_name>.lora_down.weight`` / ``.lora_up.weight``

    Each normalized target name maps to the FP32 delta ``(B @ A) * (strength * alpha / rank)``.
    The default alpha is the number of rows in A.
    The loader removes checkpoint prefixes and maps projection names to transformer parameter names.
    Fused attention combines ``to_q``, ``to_k`` and ``to_v`` under the ``qkv_proj`` key.

    Args:
        lora_path: LoRA safetensors file or directory of shards.
        transformer: Model whose parameters define the valid LoRA targets.
        transformer_prefix: Checkpoint prefix to strip, including shorter suffixes.
        strength: Multiplier for the alpha-to-rank scale.
        strict: Require at least one factor pair and reject unpaired factors, unknown
            targets, duplicates, invalid ranks, and incomplete or conflicting fused QKV
            updates. Otherwise, skip unpaired factors and targets absent from the model.
    """
    sft_paths = find_safetensors_files(lora_path)
    if not sft_paths:
        raise ValueError(f"No safetensors files found at {lora_path}")
    # This helper can run in a background thread while base components load.
    # Avoid distributed prefetch collectives here; every rank must enter those
    # from the same foreground load sequence to avoid hangs.

    raw: Dict[str, torch.Tensor] = {}
    alpha_dict: Dict[str, float] = {}
    for path in sft_paths:
        with safetensors.torch.safe_open(path, framework="pt") as f:
            for key in f.keys():
                if strict and key in raw:
                    raise ValueError(f"Duplicate LoRA key {key!r} in shard {path}")
                raw[key] = f.get_tensor(key)

    down_suffix = (".lora_A.weight", ".lora_down.weight")
    up_suffix = (".lora_B.weight", ".lora_up.weight")

    def _strip(key: str, suffixes: tuple[str, ...]) -> str | None:
        for s in suffixes:
            if key.endswith(s):
                return key[: -len(s)]
        return None

    down_keys: Dict[str, torch.Tensor] = {}
    up_keys: Dict[str, torch.Tensor] = {}
    for key, tensor in raw.items():
        base = _strip(key, down_suffix)
        if base is not None:
            if strict and base in down_keys:
                raise ValueError(f"Duplicate LoRA down factor for {base!r}: {key}")
            down_keys[base] = tensor
            continue
        base = _strip(key, up_suffix)
        if base is not None:
            if strict and base in up_keys:
                raise ValueError(f"Duplicate LoRA up factor for {base!r}: {key}")
            up_keys[base] = tensor
            continue
        if key.endswith(".alpha"):
            base_name = key[: -len(".alpha")]
            alpha_dict[base_name] = tensor.item()
    raw.clear()

    if strict and down_keys.keys() != up_keys.keys():
        missing = sorted(down_keys.keys() ^ up_keys.keys())
        raise ValueError(f"Unpaired LoRA factors: {missing[:5]}")
    if strict and not down_keys:
        raise ValueError(f"No LoRA factor pairs found at {lora_path}")

    # Build list of prefixes to try stripping, ordered from longest to
    # shortest so we prefer the most specific match.  LoRA checkpoints
    # may use the full ``model.diffusion_model.`` prefix, or just the
    # inner ``diffusion_model.`` part, depending on the exporter.
    strip_prefixes = []
    if transformer_prefix:
        strip_prefixes.append(transformer_prefix)
        parts = transformer_prefix.split(".")
        for i in range(1, len(parts)):
            suffix = ".".join(parts[i:])
            if suffix:
                strip_prefixes.append(suffix)

    model_params = {n.replace("._orig_mod.", ".") for n, _ in transformer.named_parameters()}
    deltas: Dict[str, torch.Tensor] = {}
    skipped_non_targets = 0
    resolved_targets: set[str] = set()
    for base_name in list(down_keys.keys()):
        A = down_keys.pop(base_name)  # (rank, in_features)
        B = up_keys.pop(base_name, None)  # (out_features, rank)
        if B is None:
            continue

        param_name = _map_lora_param_name(base_name, strip_prefixes)
        if not _has_lora_target(param_name, model_params):
            if strict:
                raise ValueError(f"LoRA target does not match the transformer: {base_name}")
            skipped_non_targets += 1
            continue

        target = param_name.removesuffix(".weight")
        if strict and target in resolved_targets:
            raise ValueError(
                f"Duplicate LoRA target after prefix normalization: {base_name} -> {target}"
            )
        resolved_targets.add(target)

        if strict and (A.ndim != 2 or B.ndim != 2 or A.shape[0] == 0 or A.shape[0] != B.shape[1]):
            raise ValueError(
                f"Invalid LoRA factors for {base_name!r}: A={tuple(A.shape)}, B={tuple(B.shape)}. "
                "Expected two matrices with the same positive rank."
            )
        rank = A.shape[0]
        alpha = alpha_dict.get(base_name, float(rank))
        scale = strength * alpha / rank
        delta = (B.float() @ A.float()) * scale
        deltas[param_name] = delta

    # Fuse separate to_q / to_k / to_v deltas into a single qkv_proj
    # delta when the transformer uses QKV fusion (FUSE_QKV mode).
    qkv_groups: Dict[str, List[str]] = {}
    for key in list(deltas.keys()):
        for suffix in _QKV_SUFFIXES:
            if key.endswith(suffix):
                attn_prefix = key[: -len(suffix)]
                qkv_groups.setdefault(attn_prefix, []).append(key)
                break

    for attn_prefix, keys in qkv_groups.items():
        q_key = f"{attn_prefix}.to_q"
        k_key = f"{attn_prefix}.to_k"
        v_key = f"{attn_prefix}.to_v"
        fused_key = f"{attn_prefix}.qkv_proj"

        if f"{fused_key}.weight" not in model_params:
            continue
        missing = [key for key in (q_key, k_key, v_key) if key not in deltas]
        if missing:
            if strict and any(
                key not in model_params and f"{key}.weight" not in model_params for key in keys
            ):
                raise ValueError(
                    f"Incomplete LoRA for fused attention {attn_prefix!r}: missing {missing}"
                )
            continue
        if strict and fused_key in deltas:
            raise ValueError(f"Both fused and separate LoRA deltas target {fused_key!r}")

        deltas[fused_key] = torch.cat(
            [deltas.pop(q_key), deltas.pop(k_key), deltas.pop(v_key)], dim=0
        )

    logger.info(
        f"Loaded {len(deltas)} LoRA deltas from {lora_path} "
        f"(strength={strength}, skipped_non_targets={skipped_non_targets})"
    )
    return deltas


_E2M1_VALUES = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _pad_up(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


def _dequantize_fp4_weight(
    packed_weight: torch.Tensor,
    interleaved_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    out_features: int,
    in_features: int,
    block_size: int = 16,
) -> torch.Tensor:
    """Dequantize NVFP4 packed weight (uint8) back to BF16.

    The stored weight_scale is in interleaved layout (after
    ``block_scale_interleave``).  We reverse that, unpack the FP4
    nibbles via E2M1 lookup, and apply per-block + global scales.
    """
    scale_cols = in_features // block_size
    padded_rows = _pad_up(out_features, 128)
    padded_cols = _pad_up(scale_cols, 4)

    linear_scale = torch.ops.trtllm.block_scale_interleave_reverse(
        interleaved_scale.view(padded_rows, padded_cols)
    )

    device = packed_weight.device
    scale_real = (
        linear_scale[:out_features, :scale_cols].view(torch.float8_e4m3fn).to(torch.float32)
        * weight_scale_2.float()
    ).view(out_features, scale_cols, 1)
    e2m1_table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device)

    # Dequantize 1024 rows at a time so the index and FP32 temporaries stay
    # bounded by the chunk size.
    out = torch.empty((out_features, in_features), dtype=torch.bfloat16, device=device)
    row_chunk = 1024
    for r0 in range(0, out_features, row_chunk):
        r1 = min(r0 + row_chunk, out_features)
        rows = r1 - r0
        packed_chunk = packed_weight[r0:r1]
        low_idx = (packed_chunk & 0x0F).long()
        high_idx = ((packed_chunk >> 4) & 0x0F).long()
        vals = torch.empty((rows, in_features), dtype=torch.float32, device=device)
        vals[:, 0::2] = e2m1_table[low_idx]
        vals[:, 1::2] = e2m1_table[high_idx]
        vals.view(rows, scale_cols, block_size).mul_(scale_real[r0:r1])
        out[r0:r1].copy_(vals)
    return out


def _requantize_fp4_weight(
    bf16_weight: torch.Tensor,
    block_size: int = 16,
) -> tuple:
    """Quantize BF16 weight to NVFP4 with interleaved scales.

    Returns ``(qweight, interleaved_scale, weight_scale_2)``.
    """
    qweight, linear_scale, weight_scale_2 = quantize_nvfp4(bf16_weight, block_size)
    # block_scale_interleave expects uint8; quantize_nvfp4 returns float8_e4m3fn
    interleaved_scale = torch.ops.trtllm.block_scale_interleave(linear_scale.view(torch.uint8))
    return qweight, interleaved_scale, weight_scale_2


def _is_fp8_scale_packed(
    weight_scale: torch.Tensor,
    out_features: int,
    in_features: int,
    block_size: int = 128,
) -> bool:
    """Return True when the FP8 block scale is in the packed int32 layout.

    After ``post_load_weights`` on SM100f / SM120, block scales are
    resmoothed and packed into a TMA-aligned int32 col-major tensor by
    ``transform_sf_into_required_layout``.  When that has **not**
    happened, the scale is a plain ``(nb_out, nb_in)`` float32 grid
    (the *standard* format).
    """
    if weight_scale.dtype != torch.int32 or weight_scale.ndim != 2:
        return False

    nb_in = math.ceil(in_features / block_size)
    aligned_k = align(nb_in, 4)
    expected_cols = aligned_k // 4
    return weight_scale.shape[0] == out_features and weight_scale.shape[1] == expected_cols


def _dequantize_fp8_weight(
    fp8_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    packed: bool = False,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize FP8 E4M3 storage using its scale layout.

    Handles per-tensor scales (scalar), per-output-row (rowwise) float32
    scales, standard float32 block-scale grids, and the packed int32
    layout. Scalar-scale multiplication retains BF16; rowwise/block scales
    promote the product to FP32.
    """
    bf16 = fp8_weight.to(torch.bfloat16)

    if weight_scale.numel() == 1:
        return bf16 * weight_scale.float().item()

    if weight_scale.dim() == 1:
        # Rowwise (per-output-channel) scale: one value per output row.
        return bf16 * weight_scale.float().to(bf16.device).unsqueeze(1)

    out_features, in_features = fp8_weight.shape

    if packed:
        block_scale = inverse_transform_sf(
            weight_scale,
            mn=out_features,
            k=in_features,
            block_size=block_size,
        )
    else:
        block_scale = weight_scale

    scale = block_scale.repeat_interleave(block_size, dim=0)[:out_features]
    scale = scale.repeat_interleave(block_size, dim=1)[:, :in_features]
    return bf16 * scale.to(bf16.device)


def _requantize_fp8_weight(
    bf16_weight: torch.Tensor,
    repack: bool = False,
    block_size: int = 128,
    per_tensor: bool = False,
    rowwise: bool = False,
) -> tuple:
    """Quantize floating-point (BF16 or FP32) weights to FP8 E4M3 storage.

    When *per_tensor* is True, a single scalar scale is computed from the
    tensor-wide absmax. When *rowwise* is True, one scale per output row
    (per-output-channel) is computed. Otherwise 128x128 block scales are
    used.

    When *repack* is True (block-scale only) the returned weight/scale pair
    is post-processed through ``resmooth_to_fp8_e8m0`` +
    ``transform_sf_into_required_layout`` so they match the packed layout
    expected by SM100f / SM120 GEMM kernels.

    Returns ``(qweight, scale)``.
    """
    if per_tensor:
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        amax = bf16_weight.float().abs().max().clamp(min=1e-12)
        scale = amax / fp8_max
        qw = (bf16_weight.float() / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        return qw, scale.to(bf16_weight.device)

    if rowwise:
        return quantize_fp8_rowwise(bf16_weight)

    qw, scale = quantize_fp8_blockwise(bf16_weight, block_size)

    if repack:
        qw, scale = resmooth_to_fp8_e8m0(qw, scale)
        scale = transform_sf_into_required_layout(
            scale,
            mn=qw.shape[0],
            k=qw.shape[1],
            recipe=(1, 128, 128),
            is_sfa=False,
        )

    return qw, scale


def _scale_like(scale: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return scale.to(device=reference.device, dtype=reference.dtype).reshape(reference.shape)


def _merge_fp8_lora(
    weight: torch.Tensor,
    scale: torch.Tensor,
    delta: torch.Tensor,
    sign: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge in the dequantized dtype and preserve the FP8 scale layout."""
    out_features, in_features = delta.shape
    per_tensor = scale.numel() == 1
    packed = not per_tensor and _is_fp8_scale_packed(scale, out_features, in_features)
    rowwise = not per_tensor and not packed and scale.ndim == 1
    dense = _dequantize_fp8_weight(weight, scale, packed=packed)
    dense.add_(delta.to(dense.device, dense.dtype), alpha=sign)
    merged, new_scale = _requantize_fp8_weight(
        dense, repack=packed, per_tensor=per_tensor, rowwise=rowwise
    )
    del dense
    return merged, _scale_like(new_scale, scale)


def _merge_fp4_lora(
    weight: torch.Tensor,
    scale: torch.Tensor,
    scale_2: torch.Tensor,
    delta: torch.Tensor,
    sign: float = 1.0,
) -> torch.Tensor:
    """Merge into BF16 without changing the padded rows or columns of the NVFP4 weight."""
    dense = _dequantize_fp4_weight(weight, scale, scale_2, weight.shape[0], weight.shape[1] * 2)
    dense[: delta.shape[0], : delta.shape[1]].add_(delta.to(dense.device, dense.dtype), alpha=sign)
    return dense


def _apply_lora_deltas(
    module: torch.nn.Module,
    deltas: Dict[str, torch.Tensor],
    sign: float = 1.0,
    save_bf16_weights: bool = False,
) -> tuple:
    """Add (sign=+1) or remove (sign=-1) pre-computed LoRA deltas.

    For BF16 weights the delta is added directly and later removed either
    by restoring an optional saved snapshot or by subtracting the same delta.
    For FP8-quantized weights (same shape, float8 dtype), we
    dequantize → apply → requantize.  FP4 weights are handled through
    the packed-FP4 branch because the current static and dynamic NVFP4
    load paths both store packed FP4 weights by the time LoRA deltas are
    applied.  For packed FP4, merged weights are kept in BF16 for stage 2
    inference.  The parent ``Linear`` module's ``quant_method`` is swapped
    to ``UnquantizedLinearMethod`` so inference runs with plain
    ``F.linear``.  The quantized original tensors and ``quant_method`` are
    saved so that ``_restore_lora_state`` can fully restore the original
    state afterwards.

    Returns ``(applied_count, saved_lora_state, snapshot_required_count)`` where
    *saved_lora_state* maps each touched snapshotted parameter name to its
    original tensor.  BF16 weights are snapshotted only when
    *save_bf16_weights* is true.  This does not change FP8 or FP4 LoRA
    handling: those paths always snapshot quantized state.  For packed FP4 it
    also stores the parent
    ``quant_method`` so that stage 2 can run with BF16 weights and then
    restore the exact original FP4 state without another quantization round
    trip.  *snapshot_required_count* is the number of weights that must be
    restored from saved snapshots.
    """
    applied = 0
    snapshot_required = 0
    saved_state: Dict[str, Any] = {}
    applied_deltas: Dict[str, torch.Tensor] = {}
    # Build a lookup that maps *clean* parameter names to the actual
    # Parameter objects.  torch.compile wraps each block in an
    # OptimizedModule, inserting ``._orig_mod.`` into the parameter
    # path (e.g. ``transformer_blocks.0._orig_mod.attn1.to_q.weight``).
    # We strip those segments so LoRA delta keys (which don't contain
    # ``_orig_mod``) can match.
    state: Dict[str, torch.nn.Parameter] = {}
    for raw_name, param in module.named_parameters():
        clean = raw_name.replace("._orig_mod.", ".")
        state[clean] = param

    # Always build module path → module mapping for quant_method swapping.
    module_dict: Dict[str, torch.nn.Module] = {}
    for raw_name, mod in module.named_modules():
        clean = raw_name.replace("._orig_mod.", ".")
        module_dict[clean] = mod

    try:
        for name, delta in deltas.items():
            param_name = name if name in state else f"{name}.weight"
            if param_name not in state:
                continue

            param = state[param_name]
            base = param_name.rsplit(".weight", 1)[0]

            # --- same shape ---------------------------------------------------
            if param.shape == delta.shape:
                if param.dtype in _FP8_DTYPES:
                    # FP8: dequant -> apply -> requant
                    scale_key = f"{base}.weight_scale"
                    if scale_key not in state:
                        raise RuntimeError(
                            f"Cannot apply LoRA delta to FP8 param '{param_name}': missing {scale_key}."
                        )
                    ws_param = state[scale_key]
                    saved_state[param_name] = param.data.clone()
                    saved_state[scale_key] = ws_param.data.clone()

                    qw, new_scale = _merge_fp8_lora(param.data, ws_param.data, delta, sign)
                    param.data.copy_(qw)
                    ws_param.data.copy_(new_scale)
                    snapshot_required += 1
                else:
                    if save_bf16_weights and param.dtype == torch.bfloat16:
                        saved_state[param_name] = param.data.clone()
                        snapshot_required += 1
                    # BF16: direct in-place addition, then restore by snapshot
                    # copy when memory allows or by subtracting the delta.
                    param.data.add_(
                        delta.to(param.device, param.dtype),
                        alpha=sign,
                    )
                applied_deltas[name] = delta
                applied += 1

            # --- packed FP4 (half last dim) -----------------------------------
            elif (
                param.ndim == 2
                and delta.ndim == 2
                and param.shape[0] == delta.shape[0]
                and param.shape[1] * 2 == delta.shape[1]
            ):
                scale_key = f"{base}.weight_scale"
                scale2_key = f"{base}.weight_scale_2"
                if scale_key not in state or scale2_key not in state:
                    raise RuntimeError(
                        f"Cannot apply LoRA delta to quantized param "
                        f"'{param_name}': missing {scale_key} or {scale2_key}."
                    )

                ws_param = state[scale_key]
                ws2_param = state[scale2_key]

                saved_state[param_name] = param.data.clone()
                saved_state[scale_key] = ws_param.data.clone()
                saved_state[scale2_key] = ws2_param.data.clone()

                bf16 = _merge_fp4_lora(param.data, ws_param.data, ws2_param.data, delta, sign)

                linear_mod = module_dict.get(base)
                if linear_mod is None or not isinstance(linear_mod, Linear):
                    raise RuntimeError(
                        f"Packed FP4 LoRA merge: could not find Linear module at '{base}'."
                    )

                # Packed FP4: keep the LoRA-merged weight in BF16 for stage 2.
                # This replaces packed FP4 storage (out, in//2) with BF16 storage
                # (out, in) and swaps the parent Linear to plain F.linear.
                param.data = bf16
                saved_state[f"__quant_method__{base}"] = linear_mod.quant_method
                linear_mod.quant_method = UnquantizedLinearMethod()
                snapshot_required += 1
                applied_deltas[name] = delta
                applied += 1
            else:
                logger.warning(
                    f"Shape mismatch for LoRA param '{param_name}': "
                    f"param={list(param.shape)}, delta={list(delta.shape)}. "
                    f"Skipping."
                )
    except Exception:
        if saved_state:
            _restore_lora_state(module, saved_state)
        if applied_deltas:
            _subtract_dense_lora_deltas(module, applied_deltas, saved_state)
        raise
    return applied, saved_state, snapshot_required


def _subtract_dense_lora_deltas(
    module: torch.nn.Module,
    deltas: Dict[str, torch.Tensor],
    saved_state: Dict[str, Any],
) -> int:
    """Remove LoRA deltas from dense floating-point weights.

    Quantized weights are skipped here because FP8 and FP4 are restored from
    exact snapshots in ``saved_state``.
    """
    restored = 0
    state: Dict[str, torch.nn.Parameter] = {}
    for raw_name, param in module.named_parameters():
        clean = raw_name.replace("._orig_mod.", ".")
        state[clean] = param

    for name, delta in deltas.items():
        param_name = name if name in state else f"{name}.weight"
        if param_name not in state or param_name in saved_state:
            continue

        param = state[param_name]
        if param.shape != delta.shape or param.dtype in _FP8_DTYPES:
            continue

        if not param.data.is_floating_point():
            continue

        param.data.add_(
            delta.to(param.device, param.dtype),
            alpha=-1.0,
        )
        restored += 1

    return restored


def _count_saved_lora_weight_tensors(saved_state: Dict[str, Any]) -> int:
    """Count LoRA-touched base weights restored from snapshots."""
    return sum(
        1
        for name in saved_state
        if not name.startswith("__quant_method__")
        and (name == "weight" or name.endswith(".weight"))
    )


def _restore_lora_state(
    module: torch.nn.Module,
    saved_state: Dict[str, Any],
) -> None:
    """Restore parameters and quantization state saved by ``_apply_lora_deltas``.

    Handles three cases:
    - Regular tensors (same shape/dtype): restored via ``.data.copy_()``.
    - BF16-swapped FP4 weights (shape/dtype changed for stage 2):
      restored via ``.data =`` assignment to replace the storage.
    - Saved ``quant_method`` objects (keys starting with
      ``__quant_method__``): re-assigned to the corresponding Linear module.
    """
    state: Dict[str, torch.nn.Parameter] = {}
    for raw_name, param in module.named_parameters():
        clean = raw_name.replace("._orig_mod.", ".")
        state[clean] = param

    module_dict: Dict[str, torch.nn.Module] = {}
    for raw_name, mod in module.named_modules():
        clean = raw_name.replace("._orig_mod.", ".")
        module_dict[clean] = mod

    for name, data in saved_state.items():
        if name.startswith("__quant_method__"):
            mod_path = name[len("__quant_method__") :]
            mod = module_dict.get(mod_path)
            if mod is None or not isinstance(mod, Linear):
                raise RuntimeError(
                    f"Could not restore quant_method for Linear module '{mod_path}'."
                )
            mod.quant_method = data
        elif name in state:
            param = state[name]
            if param.data.shape == data.shape and param.data.dtype == data.dtype:
                param.data.copy_(data)
            else:
                # Shape or dtype changed (e.g. BF16 swap): replace storage.
                param.data = data


@dataclass
class _PersistentLoRAParamState:
    param_name: str
    precision: str
    weight_param: torch.nn.Parameter
    original_weight: torch.Tensor
    merged_weight: torch.Tensor
    scale_params: Dict[str, torch.Tensor] = field(default_factory=dict)
    original_scales: Dict[str, torch.Tensor] = field(default_factory=dict)
    merged_scales: Dict[str, torch.Tensor] = field(default_factory=dict)
    linear_module: Optional[Linear] = None
    original_quant_method: Optional[Any] = None
    merged_quant_method: Optional[Any] = None


class PersistentLoRAWeightCache:
    """Keep unmerged and merged LoRA-touched weights resident.

    LTX-family pipelines prepare original and merged parameter storage for
    their stage-2 distilled LoRA execution paths.
    It removes per-request merge/unmerge math by rebinding parameter storage to
    precomputed resident tensors.  FP8 and FP4 keep exact original quantized
    state. By default, FP4's merged state is BF16 and swaps the parent Linear
    to UnquantizedLinearMethod. Callers may instead requantize the merged FP4
    weights and keep the original quantized Linear method.
    """

    def __init__(
        self,
        entries: List[_PersistentLoRAParamState],
    ) -> None:
        self._entries = entries
        self._bound_state = "original"

    @property
    def applied_count(self) -> int:
        """Return the total number of delta entries across all cached model variants."""
        return len(self._entries)

    @staticmethod
    def _module_state(
        module: torch.nn.Module,
    ) -> tuple[Dict[str, torch.nn.Parameter], Dict[str, torch.nn.Module]]:
        state: Dict[str, torch.nn.Parameter] = {}
        for raw_name, param in module.named_parameters():
            clean = raw_name.replace("._orig_mod.", ".")
            state[clean] = param

        module_dict: Dict[str, torch.nn.Module] = {}
        for raw_name, mod in module.named_modules():
            clean = raw_name.replace("._orig_mod.", ".")
            module_dict[clean] = mod

        return state, module_dict

    @classmethod
    def build(
        cls,
        module: torch.nn.Module,
        deltas: Dict[str, torch.Tensor],
        *,
        requantize_fp4: bool = False,
    ) -> "PersistentLoRAWeightCache":
        """Prepare resident original and LoRA-merged parameter storage.

        Args:
            module: Transformer whose parameter storage is switched between stages.
            deltas: Dense LoRA deltas keyed by target parameter name.
            requantize_fp4: Requantize merged NVFP4 weights instead of using the
                default BF16 refinement weights and unquantized Linear method.
        """
        state, module_dict = cls._module_state(module)
        entries: List[_PersistentLoRAParamState] = []

        for name, delta in deltas.items():
            param_name = name if name in state else f"{name}.weight"
            if param_name not in state:
                continue

            param = state[param_name]
            base = param_name.rsplit(".weight", 1)[0]
            linear_mod = module_dict.get(base)

            if param.shape == delta.shape:
                if param.dtype in _FP8_DTYPES:
                    scale_key = f"{base}.weight_scale"
                    if scale_key not in state:
                        raise RuntimeError(
                            f"Cannot build persistent LoRA state for FP8 param "
                            f"'{param_name}': missing {scale_key}."
                        )

                    ws_param = state[scale_key]
                    qw, new_scale = _merge_fp8_lora(param.data, ws_param.data, delta)
                    scale_params: Dict[str, torch.Tensor] = {scale_key: ws_param}
                    original_scales = {scale_key: ws_param.data}
                    merged_scales = {scale_key: new_scale}
                    entries.append(
                        _PersistentLoRAParamState(
                            param_name=param_name,
                            precision="fp8",
                            weight_param=param,
                            original_weight=param.data,
                            merged_weight=qw,
                            scale_params=scale_params,
                            original_scales=original_scales,
                            merged_scales=merged_scales,
                        )
                    )
                else:
                    merged = param.data.clone()
                    merged.add_(delta.to(merged.device, merged.dtype))
                    precision = "bf16" if param.dtype == torch.bfloat16 else str(param.dtype)
                    entries.append(
                        _PersistentLoRAParamState(
                            param_name=param_name,
                            precision=precision,
                            weight_param=param,
                            original_weight=param.data,
                            merged_weight=merged,
                        )
                    )
                continue

            if (
                param.dtype == torch.uint8
                and param.ndim == 2
                and delta.ndim == 2
                and (
                    (param.shape[0] == delta.shape[0] and param.shape[1] * 2 == delta.shape[1])
                    or (
                        requantize_fp4
                        and isinstance(linear_mod, Linear)
                        and delta.shape == (linear_mod.out_features, linear_mod.in_features)
                        and param.shape[0] >= delta.shape[0]
                        and param.shape[1] * 2 >= delta.shape[1]
                    )
                )
            ):
                scale_key = f"{base}.weight_scale"
                scale2_key = f"{base}.weight_scale_2"
                if scale_key not in state or scale2_key not in state:
                    raise RuntimeError(
                        f"Cannot build persistent LoRA state for packed FP4 param "
                        f"'{param_name}': missing {scale_key} or {scale2_key}."
                    )

                ws_param = state[scale_key]
                ws2_param = state[scale2_key]
                bf16 = _merge_fp4_lora(param.data, ws_param.data, ws2_param.data, delta)

                if linear_mod is None or not isinstance(linear_mod, Linear):
                    raise RuntimeError(
                        f"Packed FP4 persistent LoRA state: could not find "
                        f"Linear module at '{base}'."
                    )

                scale_params = {scale_key: ws_param, scale2_key: ws2_param}
                original_scales = {key: value.data for key, value in scale_params.items()}
                merged_scales = dict(original_scales)
                merged_weight = bf16
                merged_quant_method = UnquantizedLinearMethod()
                if requantize_fp4:
                    merged_weight, merged_scale, merged_scale_2 = _requantize_fp4_weight(bf16)
                    merged_scales[scale_key] = _scale_like(merged_scale, ws_param.data)
                    merged_scales[scale2_key] = _scale_like(merged_scale_2, ws2_param.data)
                    merged_quant_method = linear_mod.quant_method
                    alpha_key = f"{base}.alpha"
                    if alpha_key in state:
                        alpha_param = state[alpha_key]
                        scale_params[alpha_key] = alpha_param
                        original_scales[alpha_key] = alpha_param.data
                        merged_scales[alpha_key] = _scale_like(
                            alpha_param.data * merged_scale_2 / ws2_param.data, alpha_param.data
                        )

                entries.append(
                    _PersistentLoRAParamState(
                        param_name=param_name,
                        precision="fp4",
                        weight_param=param,
                        original_weight=param.data,
                        merged_weight=merged_weight,
                        scale_params=scale_params,
                        original_scales=original_scales,
                        merged_scales=merged_scales,
                        linear_module=linear_mod,
                        original_quant_method=linear_mod.quant_method,
                        merged_quant_method=merged_quant_method,
                    )
                )
                continue

            logger.warning(
                f"Shape mismatch for persistent LoRA param '{param_name}': "
                f"param={list(param.shape)}, delta={list(delta.shape)}. "
                f"Skipping."
            )

        return cls(entries)

    def bind_original(self) -> None:
        for entry in self._entries:
            entry.weight_param.data = entry.original_weight
            for scale_name, scale_param in entry.scale_params.items():
                scale_param.data = entry.original_scales[scale_name]
            if entry.linear_module is not None:
                entry.linear_module.quant_method = entry.original_quant_method
        self._bound_state = "original"

    @property
    def bound_state(self) -> str:
        """The binding state read by graph keys and pipeline lifecycle code."""
        return self._bound_state

    def extend(self, other: "PersistentLoRAWeightCache") -> None:
        """Add another model's prepared state without exposing parameter entries."""
        if self.bound_state != "original" or other.bound_state != "original":
            raise RuntimeError("LoRA caches can only be combined while bound to original weights.")
        self._entries.extend(other._entries)

    def bind_merged(self) -> None:
        for entry in self._entries:
            entry.weight_param.data = entry.merged_weight
            for scale_name, scale_param in entry.scale_params.items():
                scale_param.data = entry.merged_scales[scale_name]
            if entry.linear_module is not None:
                entry.linear_module.quant_method = entry.merged_quant_method
        self._bound_state = "merged"

    def precision_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in self._entries:
            counts[entry.precision] = counts.get(entry.precision, 0) + 1
        return counts

    def clear(self) -> None:
        """Restore original parameter bindings and release all cached merged tensors."""
        if self._entries:
            self.bind_original()
            self._entries.clear()
