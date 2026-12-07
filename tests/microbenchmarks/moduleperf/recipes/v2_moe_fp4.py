# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic operand and weight-layout recipe for ``fp4_block_scale_moe_runner``.

The layout mirrors the proven in-repo construction rather than re-deriving it:

* FC1 rows are the already-concatenated ``[up | gate]`` stack, interleaved and
  then 32-row shuffled; FC2 rows use the 32-row shuffle.  This is the pure-torch
  recipe in ``tests/unittest/_torch/modeling_v2/moe/_fp4_moe_test_utils.py:192-253``
  and the production transform in
  ``tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/weights.py:194-287``.
* FC1/FC2 block scales use the 128x4 swizzle proved equal to
  ``torch.ops.trtllm.block_scale_interleave`` in
  ``tests/unittest/_torch/modeling_v2/moe/ops/test_modeling_v2_fp4_block_scale_moe_runner.py:162-187``.
* The pre-routed call arguments and inert routing parameters mirror
  ``tests/unittest/_torch/modeling_v2/moe/_fp4_moe_test_utils.py:299-359`` and
  the production call in
  ``tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/modeling.py:681-713``.

Input-distribution boundary: the closed P0 CSV grammar has no token or payload
column for explicit expert ids, so the executable harness exposes ``balanced``,
``random`` and ``hotspot`` through ``expert_pattern``.  ``fixed_ids`` remains a
direct recipe API for tests and future recipe-specific configuration; the CSV
adapter rejects that token rather than silently inventing an unregistered
schema extension.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .moe_v1_models import get_v1_model_info

RECIPE_NAME = "v2_moe_fp4"
LAYOUT_VERSION = "fp4_block_scale/v1"
WEIGHT_LAYOUT = "packed_swizzled_fc1_fc2"
SF_VEC_SIZE = 16

# The catalog entry documents this as DeepSeek-R1-0528's routed geometry at
# catalog/moe/fp4_block_scale_moe_runner.py:131-152.  It is also the geometry
# whose 64-wide expert window is the first certified cell used by the P0 smoke row.
R1_GEOMETRY = {
    "hidden_size": 7168,
    "intermediate_size": 2048,
    "num_experts": 256,
    "top_k": 8,
}

# qwen4_exp's many-small-experts geometry is documented in the entry test at
# tests/unittest/_torch/modeling_v2/moe/ops/test_modeling_v2_fp4_block_scale_moe_runner.py:139-156.
QWEN4_EXP_GEOMETRY = {
    "hidden_size": 2560,
    "intermediate_size": 640,
    "num_experts": 512,
    "top_k": 10,
}

# A small geometry from the entry test's other-geometry matrix
# (tests/unittest/_torch/modeling_v2/moe/ops/
# test_modeling_v2_fp4_block_scale_moe_runner.py:238-244).
# It is useful for local constructor tests and future cheap smoke rows.
SMALL_TEST_GEOMETRY = {
    "hidden_size": 256,
    "intermediate_size": 128,
    "num_experts": 8,
    "top_k": 2,
}


@dataclass(frozen=True)
class Fp4MoeGeometry:
    """Shape parameters of one NVFP4 routed-expert stack."""

    key: str
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    geometry_source: str


def bench_moe_geometry(key: str, preset: Optional[str] = None) -> Fp4MoeGeometry:
    """Derive ``key``'s routed-expert geometry from bench_moe's ``BUILT_IN_MODELS[preset]``.

    ``preset`` defaults to ``key``.

    Raises:
        ValueError: if ``preset`` is not a bench_moe built-in model preset.
    """
    preset = key if preset is None else preset
    try:
        info = get_v1_model_info(preset)
    except KeyError as exc:
        raise ValueError(
            f"FP4_MODEL_GEOMETRIES entry {key!r} references bench_moe preset {preset!r}, "
            "which is missing from tests/microbenchmarks/bench_moe/specs.py:BUILT_IN_MODELS"
        ) from exc
    return Fp4MoeGeometry(
        key=key,
        hidden_size=info.hidden_size,
        intermediate_size=info.intermediate_size,
        num_experts=info.num_experts,
        top_k=info.top_k,
        geometry_source=f'tests/microbenchmarks/bench_moe/specs.py:BUILT_IN_MODELS["{preset}"]',
    )


FP4_MODEL_GEOMETRIES = {
    "fp4_block_scale_moe_runner": Fp4MoeGeometry(
        key="fp4_block_scale_moe_runner",
        geometry_source=(
            "tensorrt_llm/_torch/modeling_v2/catalog/moe/fp4_block_scale_moe_runner.py:131-152"
        ),
        **R1_GEOMETRY,
    ),
    "deepseek_r1_nvfp4": Fp4MoeGeometry(
        key="deepseek_r1_nvfp4",
        geometry_source=(
            "tensorrt_llm/_torch/modeling_v2/catalog/moe/fp4_block_scale_moe_runner.py:131-152"
        ),
        **R1_GEOMETRY,
    ),
    "qwen4_exp_nvfp4": Fp4MoeGeometry(
        key="qwen4_exp_nvfp4",
        geometry_source=(
            "tests/unittest/_torch/modeling_v2/moe/ops/"
            "test_modeling_v2_fp4_block_scale_moe_runner.py:139-156"
        ),
        **QWEN4_EXP_GEOMETRY,
    ),
    "fp4_block_scale_test_h256_i128_e8_k2": Fp4MoeGeometry(
        key="fp4_block_scale_test_h256_i128_e8_k2",
        geometry_source=(
            "tests/unittest/_torch/modeling_v2/moe/ops/"
            "test_modeling_v2_fp4_block_scale_moe_runner.py:238-244"
        ),
        **SMALL_TEST_GEOMETRY,
    ),
    "deepseek_v4_1_flash": bench_moe_geometry("deepseek_v4_1_flash"),
    "kimi_k3_1_pro": bench_moe_geometry("kimi_k3_1_pro"),
    "glm_5_3": bench_moe_geometry("glm_5_3"),
    "glm_5_3_flash": bench_moe_geometry("glm_5_3_flash"),
    "minimax_m3_1_flash": bench_moe_geometry("minimax_m3_1_flash"),
    "reflection_beam": bench_moe_geometry("reflection_beam"),
    "inkling_2_small": bench_moe_geometry("inkling_2_small"),
    "mistral_large_4": bench_moe_geometry("mistral_large_4"),
    "muse_spark_open": bench_moe_geometry("muse_spark_open"),
}


def get_geometry(model: str) -> Fp4MoeGeometry:
    """Return the registered geometry for ``model`` or fail explicitly."""
    try:
        return FP4_MODEL_GEOMETRIES[model]
    except KeyError as exc:
        known = ", ".join(sorted(FP4_MODEL_GEOMETRIES))
        raise ValueError(
            f"unknown fp4_block_scale model key {model!r}; known keys: {known}"
        ) from exc


def stable_seed(*parts: object) -> int:
    """Stable non-negative seed derived from immutable candidate identity parts."""
    text = "\x1f".join(str(part) for part in parts)
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**31 - 1)


def validate_layout_geometry(hidden_size: int, intermediate_size: int) -> None:
    """Validate every alignment assumption the packed/swizzled layout relies on.

    The op's own guard requires hidden size to be a multiple of 256
    (``catalog/moe/fp4_block_scale_moe_runner.py:871-878``).  The other checks
    are the no-padding requirements of the 128x4 scale swizzle and 32-row shuffle
    stated by the layout test at ``test_modeling_v2_fp4_block_scale_moe_runner.py:162-170``.
    """
    if hidden_size <= 0 or intermediate_size <= 0:
        raise ValueError("hidden_size and intermediate_size must be positive")
    if hidden_size % 256 != 0:
        raise ValueError("hidden_size must be a multiple of 256 for fp4_block_scale_moe_runner")
    if intermediate_size % SF_VEC_SIZE != 0:
        raise ValueError("intermediate_size must be a multiple of 16")
    if (2 * intermediate_size) % 128 != 0:
        raise ValueError("2 * intermediate_size must be a multiple of 128 for the FC1 swizzle")
    if hidden_size % 128 != 0:
        raise ValueError("hidden_size must be a multiple of 128 for the FC2 swizzle")
    if (hidden_size // SF_VEC_SIZE) % 4 != 0:
        raise ValueError("hidden_size / 16 must be a multiple of 4 for scale swizzling")
    if (intermediate_size // SF_VEC_SIZE) % 4 != 0:
        raise ValueError("intermediate_size / 16 must be a multiple of 4 for scale swizzling")


def block32_perm_indices(rows: int) -> list[int]:
    """Gather indices of the 32-row block shuffle.

    Within each block, source row ``4u + v`` lands at destination row ``8v + u``.
    This is the pure-Python equivalent of
    ``_fp4_moe_test_utils.py:192-200`` and production ``weights.py:194-204``.
    """
    if rows % 32 != 0:
        raise ValueError(f"row count must be a multiple of 32 for the block shuffle; got {rows}")
    result = [0] * rows
    for block in range(rows // 32):
        base = 32 * block
        for src in range(32):
            dst = (src % 4) * 8 + src // 4
            result[base + dst] = base + src
    return result


def interleave_up_gate_perm_indices(rows: int) -> list[int]:
    """Gather indices interleaving an ``[up | gate]`` row stack as up0, gate0, ..."""
    if rows % 2 != 0:
        raise ValueError(f"FC1 row count must be even; got {rows}")
    result = [0] * rows
    half = rows // 2
    result[0::2] = range(half)
    result[1::2] = range(half, rows)
    return result


def fc1_perm_indices(rows: int) -> list[int]:
    """Gather indices composing gate/up interleave followed by the 32-row shuffle.

    ``interleave[block32[d]]`` is the composition used by
    ``_fp4_moe_test_utils.py:225-226`` and production ``weights.py:216-218``.
    """
    interleave = interleave_up_gate_perm_indices(rows)
    block32 = block32_perm_indices(rows)
    return [interleave[block32[row]] for row in range(rows)]


def swizzled_scale_flat_index(row: int, col: int, rows: int, cols: int) -> int:
    """Flat destination index of scale ``(row, col)`` in the 128x4 swizzle.

    The formula is documented and implemented in
    ``tests/unittest/_torch/modeling_v2/moe/_fp4_moe_test_utils.py:212-222``.
    """
    if row < 0 or row >= rows or col < 0 or col >= cols:
        raise ValueError("scale coordinate outside the matrix")
    return (
        (row // 128) * 512 * (cols // 4)
        + (col // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (col % 4)
    )


def _torch():
    import torch

    return torch


def _swizzle_scales_torch(scales: Any) -> Any:
    """Torch implementation of the proven 128x4 scale swizzle.

    ``scales`` is ``[E, M, C]`` uint8 or float8_e4m3fn storage viewed as uint8.
    The returned tensor has the same shape and dtype-kind storage, contiguous in
    the swizzled byte order.  See ``_fp4_moe_test_utils.py:212-222``.
    """
    e, rows, cols = scales.shape
    if rows % 128 != 0 or cols % 4 != 0:
        raise ValueError(
            f"scale swizzle requires rows % 128 == 0 and cols % 4 == 0; got {(rows, cols)}"
        )
    view = scales.reshape(e, rows // 128, 4, 32, cols // 4, 4)
    return view.permute(0, 1, 4, 3, 2, 5).reshape(e, rows, cols).contiguous()


def prepare_fc1(fused_packed: Any, fused_scales: Any) -> tuple[Any, Any]:
    """Prepare one fused FC1 operand stack in the kernel layout.

    Args:
        fused_packed: ``[E, 2I, H/2]`` uint8 packed E2M1 values in logical
            ``[up | gate]`` row order.
        fused_scales: ``[E, 2I, H/16]`` float8_e4m3fn or uint8 block scales in
            the same logical row order.

    Returns:
        ``(gemm1_weights, gemm1_weights_scale)``, matching the construction at
        ``_fp4_moe_test_utils.py:229-241``.
    """
    torch = _torch()
    rows = fused_packed.shape[1]
    perm = torch.tensor(fc1_perm_indices(rows), dtype=torch.long, device=fused_packed.device)
    weights = torch.index_select(fused_packed, 1, perm).contiguous()
    scales_u8 = fused_scales.view(torch.uint8)
    scales = torch.index_select(scales_u8, 1, perm)
    scales = _swizzle_scales_torch(scales).view(torch.float8_e4m3fn).contiguous()
    return weights, scales


def prepare_fc2(down_packed: Any, down_scales: Any) -> tuple[Any, Any]:
    """Prepare one FC2/down operand stack in the kernel layout.

    ``down_packed`` is ``[E, H, I/2]`` uint8 and ``down_scales`` is
    ``[E, H, I/16]``.  Mirrors ``_fp4_moe_test_utils.py:244-253``.
    """
    torch = _torch()
    rows = down_packed.shape[1]
    perm = torch.tensor(block32_perm_indices(rows), dtype=torch.long, device=down_packed.device)
    weights = torch.index_select(down_packed, 1, perm).contiguous()
    scales_u8 = down_scales.view(torch.uint8)
    scales = torch.index_select(scales_u8, 1, perm)
    scales = _swizzle_scales_torch(scales).view(torch.float8_e4m3fn).contiguous()
    return weights, scales


def _random_block_scales(shape: Sequence[int], device: Any, generator: Any) -> Any:
    """Power-of-two E4M3 block scales, the exact distribution used by the entry test."""
    torch = _torch()
    exponents = torch.randint(
        -2,
        1,
        tuple(shape),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).float()
    return torch.exp2(exponents).to(torch.float8_e4m3fn).contiguous()


def build_weights(
    *,
    geometry: Fp4MoeGeometry,
    local_num_experts: int,
    local_expert_offset: int,
    moe_tp_size: int,
    tp_rank: int,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    """Build deterministic synthetic kernel-ready weights for this rank.

    The random tensor is created directly in the logical fused ``[up | gate]``
    order before the proven row gather.  Since every row is iid synthetic data,
    this is equivalent to drawing up/gate separately and concatenating them, but
    avoids a second multi-hundred-MiB copy for the R1 geometry.  The layout pass
    itself is exactly the proven one.
    """
    if local_num_experts <= 0:
        raise ValueError("local_num_experts must be positive")
    if local_expert_offset < 0 or local_expert_offset + local_num_experts > geometry.num_experts:
        raise ValueError(
            "invalid expert window "
            f"({local_expert_offset}, {local_num_experts}) for {geometry.num_experts} experts"
        )
    if moe_tp_size <= 0 or geometry.intermediate_size % moe_tp_size != 0:
        raise ValueError(
            f"intermediate_size {geometry.intermediate_size} is not divisible by "
            f"moe_tp_size {moe_tp_size}"
        )
    if tp_rank < 0 or tp_rank >= moe_tp_size:
        raise ValueError(f"tp_rank {tp_rank} outside moe_tp_size {moe_tp_size}")

    intermediate = geometry.intermediate_size // moe_tp_size
    validate_layout_geometry(geometry.hidden_size, intermediate)

    torch = _torch()
    generator = torch.Generator(device=device).manual_seed(seed)
    e = local_num_experts
    hidden = geometry.hidden_size

    # Random uint8 bytes are exactly a random pairing of independent E2M1 codes:
    # low nibble first, high nibble second, as documented in the op at
    # catalog/moe/fp4_block_scale_moe_runner.py:330-342 and generated explicitly
    # in _fp4_moe_test_utils.py:136-152.
    fc1_packed = torch.randint(
        0,
        256,
        (e, 2 * intermediate, hidden // 2),
        dtype=torch.uint8,
        device=device,
        generator=generator,
    )
    fc1_scales = _random_block_scales(
        (e, 2 * intermediate, hidden // SF_VEC_SIZE), device, generator
    )
    down_packed = torch.randint(
        0,
        256,
        (e, hidden, intermediate // 2),
        dtype=torch.uint8,
        device=device,
        generator=generator,
    )
    down_scales = _random_block_scales((e, hidden, intermediate // SF_VEC_SIZE), device, generator)

    gemm1_weights, gemm1_weights_scale = prepare_fc1(fc1_packed, fc1_scales)
    gemm2_weights, gemm2_weights_scale = prepare_fc2(down_packed, down_scales)

    # Drop the unshuffled tensors before returning so only the kernel-ready
    # layout remains live in the adapter handle.
    del fc1_packed, fc1_scales, down_packed, down_scales
    return {
        "gemm1_weights": gemm1_weights,
        "gemm1_weights_scale": gemm1_weights_scale,
        "gemm2_weights": gemm2_weights,
        "gemm2_weights_scale": gemm2_weights_scale,
        "intermediate_size": intermediate,
    }


def build_scalars(
    *,
    local_num_experts: int,
    activation_global_scale: float,
    fc2_global_scale: float,
    device: Any,
) -> tuple[Any, Any, Any]:
    """Build ``(output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar)``.

    This is the unit-weight-global-scale case of the proven helper at
    ``tests/unittest/_torch/modeling_v2/moe/_fp4_moe_test_utils.py:284-296``:
    ``a1 = 1/g1``, ``a2 = 1/g2``, then ``(a1*g2, a1, a2)``.
    """
    if activation_global_scale <= 0.0 or fc2_global_scale <= 0.0:
        raise ValueError("NVFP4 global scales must be positive")
    torch = _torch()
    a1 = torch.full(
        (local_num_experts,),
        1.0 / activation_global_scale,
        dtype=torch.float32,
        device=device,
    )
    a2 = torch.full(
        (local_num_experts,), 1.0 / fc2_global_scale, dtype=torch.float32, device=device
    )
    return (a1 * fc2_global_scale).contiguous(), a1.contiguous(), a2.contiguous()


def make_activation(
    *,
    num_tokens: int,
    hidden_size: int,
    seed: int,
    device: Any,
) -> tuple[Any, Any]:
    """Create ``(hidden_states, hidden_states_scale)`` in the op's linear NVFP4 layout.

    The bit layout is the one generated by the entry-test helper at
    ``_fp4_moe_test_utils.py:172-189``: ``hidden_states`` is ``[T, H/2]`` uint8
    with the even element in the low nibble, and ``hidden_states_scale`` is the
    flat linear ``[T * H/16]`` E4M3 scale buffer.  The entry test pins this
    linear pairing against ``fp4_quantize`` at
    ``test_modeling_v2_fp4_block_scale_moe_runner.py:353-369``.
    """
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if hidden_size % (2 * SF_VEC_SIZE) != 0:
        raise ValueError("hidden_size must be a multiple of 32 for NVFP4 activation packing")
    torch = _torch()
    generator = torch.Generator(device=device).manual_seed(seed)
    codes = torch.randint(
        0,
        16,
        (num_tokens, hidden_size),
        dtype=torch.uint8,
        device=device,
        generator=generator,
    )
    exponents = torch.randint(
        -2,
        1,
        (num_tokens, hidden_size // SF_VEC_SIZE),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).float()
    scales = torch.exp2(exponents).to(torch.float8_e4m3fn)
    data = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return data, scales.reshape(-1).contiguous()


def parse_expert_pattern(pattern: str) -> tuple[str, dict[str, Any]]:
    """Parse the P0 subset of the closed MoE ``expert_pattern`` grammar.

    ``fixed_ids`` is intentionally a recipe-level distribution even though the
    closed CSV grammar in the P0 plan does not expose it as an
    ``expert_pattern`` token.  It can be passed through ``fixed_ids`` by tests or
    future recipe-specific configuration without weakening CSV validation.
    """
    text = (pattern or "balanced").strip()
    if text == "fixed_ids":
        return text, {}
    parts = [part.strip() for part in text.split(",") if part.strip()]
    name = parts[0] if parts else "balanced"
    if name in {"balanced", "random"} and len(parts) == 1:
        return name, {}
    if name not in {"hotspot", "expert_hotspot"}:
        raise ValueError(
            f"unsupported v2 fp4 expert_pattern {pattern!r}; "
            "P0 supports balanced, random, hotspot/expert_hotspot"
        )
    # The closed CSV grammar calls the distribution "hotspot"; the adapter
    # design note calls it "expert_hotspot".  Accept both spellings but use one
    # canonical implementation branch.
    name = "hotspot"
    params: dict[str, Any] = {}
    for item in parts[1:]:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"malformed expert_pattern item {item!r}")
        if key == "hotness":
            params[key] = float(value)
            if not 0.0 <= params[key] <= 1.0:
                raise ValueError("expert_pattern hotness must be in [0, 1]")
        elif key == "active_experts":
            params[key] = int(value)
            if params[key] <= 0:
                raise ValueError("expert_pattern active_experts must be positive")
        else:
            raise ValueError(f"unknown expert_pattern key {key!r}")
    if ("hotness" in params) == ("active_experts" in params):
        raise ValueError("hotspot requires exactly one of hotness= or active_experts=")
    return name, params


def make_topk(
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    expert_pattern: str,
    seed: int,
    device: Any,
    fixed_ids: Optional[Sequence[int]] = None,
) -> tuple[Any, Any]:
    """Create deterministic pre-routed ``topk_ids`` and ``topk_weights``.

    Random routing follows the proven pre-routed helper exactly
    (``_fp4_moe_test_utils.py:508-514``): distinct ids per row, int32 ids and
    bf16 weights.  Balanced routing is a cycle over the global expert id space,
    so an EP window receives the same balanced share on every rank.  Hotspot and
    fixed-id routing are deterministic materializations for controlled stress.
    """
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"top_k {top_k} outside (0, num_experts={num_experts}]")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")

    torch = _torch()
    generator = torch.Generator(device=device).manual_seed(seed)
    name, params = parse_expert_pattern(expert_pattern)

    if name == "random":
        ids = torch.stack(
            [
                torch.randperm(num_experts, device=device, generator=generator)[:top_k]
                for _ in range(num_tokens)
            ]
        ).to(torch.int32)
    elif name == "balanced":
        flat = torch.arange(num_tokens * top_k, device=device, dtype=torch.int64) % num_experts
        ids = flat.reshape(num_tokens, top_k).to(torch.int32)
    elif name == "fixed_ids":
        values = list(fixed_ids if fixed_ids is not None else range(top_k))
        if len(values) == top_k:
            values = values * num_tokens
        if len(values) != num_tokens * top_k:
            raise ValueError(
                "fixed_ids must contain either top_k ids or num_tokens * top_k flattened ids"
            )
        for row in range(num_tokens):
            selected = values[row * top_k : (row + 1) * top_k]
            if len(set(selected)) != top_k:
                raise ValueError(f"fixed_ids row {row} contains a duplicate expert id")
            if min(selected) < 0 or max(selected) >= num_experts:
                raise ValueError("fixed_ids contains an id outside [0, num_experts)")
        ids = torch.tensor(values, dtype=torch.int32, device=device).reshape(num_tokens, top_k)
    elif name == "hotspot" and "active_experts" in params:
        active = params["active_experts"]
        if active < top_k:
            raise ValueError(
                "hotspot active_experts must be at least top_k so every row has distinct expert ids"
            )
        if active > num_experts:
            raise ValueError("hotspot active_experts may not exceed num_experts")
        flat = torch.arange(num_tokens * top_k, device=device, dtype=torch.int64) % active
        ids = flat.reshape(num_tokens, top_k).to(torch.int32)
    elif name == "hotspot":
        hotness = params["hotness"]
        if num_experts == 1:
            ids = torch.zeros((num_tokens, top_k), dtype=torch.int32, device=device)
        else:
            # Weighted sampling without replacement keeps router-valid distinct
            # ids while concentrating probability mass on global expert 0.
            rest = max((1.0 - hotness) / (num_experts - 1), 1e-12)
            probs = torch.full((num_experts,), rest, dtype=torch.float32, device=device)
            probs[0] = max(hotness, 1e-12)
            probs = probs / probs.sum()
            ids = torch.multinomial(
                probs.unsqueeze(0).expand(num_tokens, num_experts).contiguous(),
                top_k,
                replacement=False,
                generator=generator,
            ).to(torch.int32)
    else:
        raise AssertionError(f"unhandled expert_pattern {name!r}")

    weights = torch.rand(
        (num_tokens, top_k), dtype=torch.float32, device=device, generator=generator
    ).to(torch.bfloat16)
    return ids.contiguous(), weights.contiguous()


def weight_provenance() -> dict[str, Any]:
    """Raw-result weight provenance block required by PLAN §4.6."""
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": WEIGHT_LAYOUT,
        "layout_version": LAYOUT_VERSION,
        "layout_recipe": (
            "fc1=[up|gate] row interleave then 32-row block shuffle; "
            "fc2=32-row block shuffle; scales=128x4 swizzle"
        ),
        "checkpoint": None,
        "layout_references": [
            "tests/unittest/_torch/modeling_v2/moe/_fp4_moe_test_utils.py:192-253",
            "tests/unittest/_torch/modeling_v2/moe/_fp4_moe_test_utils.py:284-359",
            "tests/unittest/_torch/modeling_v2/moe/ops/"
            "test_modeling_v2_fp4_block_scale_moe_runner.py:162-187",
            "tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/"
            "r1_0528_nvfp4__sm_10x__default/weights.py:194-287",
            "tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/"
            "r1_0528_nvfp4__sm_10x__default/modeling.py:681-713",
        ],
    }


def activation_provenance() -> dict[str, str]:
    """Machine-readable activation layout description for input metadata."""
    return {
        "hidden_states": "packed_nvfp4_uint8_low_nibble_first",
        "hidden_states_scale": "linear_e4m3_one_per_16_elements",
        "reference": "tests/unittest/_torch/modeling_v2/moe/_fp4_moe_test_utils.py:172-189",
    }


__all__ = [
    "FP4_MODEL_GEOMETRIES",
    "LAYOUT_VERSION",
    "RECIPE_NAME",
    "SF_VEC_SIZE",
    "WEIGHT_LAYOUT",
    "Fp4MoeGeometry",
    "activation_provenance",
    "bench_moe_geometry",
    "block32_perm_indices",
    "build_scalars",
    "build_weights",
    "fc1_perm_indices",
    "get_geometry",
    "interleave_up_gate_perm_indices",
    "make_activation",
    "make_topk",
    "parse_expert_pattern",
    "prepare_fc1",
    "prepare_fc2",
    "stable_seed",
    "swizzled_scale_flat_index",
    "validate_layout_geometry",
    "weight_provenance",
]
