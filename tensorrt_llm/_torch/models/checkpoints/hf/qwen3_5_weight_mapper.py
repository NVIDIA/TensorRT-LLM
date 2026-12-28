# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import math
import re
from collections import defaultdict

import torch
from torch import nn

from tensorrt_llm._torch.models.checkpoints.base_weight_loader import ConsumableWeightsDict
from tensorrt_llm._torch.models.checkpoints.hf.qwen3_next_weight_mapper import (
    Qwen3NextHfWeightMapper,
)
from tensorrt_llm._torch.models.modeling_utils import (
    concatenate_weights_by_tp_rank,
    register_mapper,
)
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.weight_owner import is_moe_weight_owner
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization import QuantAlgo

_FP8_2D_BLOCK_SIZE = 128


def _check_packed_int4(
    tensors: dict[str, torch.Tensor], keys: set[str], rows: tuple[int, ...], prefix: str
) -> tuple[int, ...]:
    """Validate packed projection storage and return physical row counts."""
    if not all(tensors[key].dtype in (torch.uint8, torch.int8) for key in keys):
        raise ValueError(f"Cannot fuse packed INT4 and unpacked weights for {prefix}")
    if len({tensors[key].dtype for key in keys}) != 1:
        raise ValueError(f"Packed INT4 projections must have the same storage dtype for {prefix}")
    if any(row % 2 != 0 for row in rows):
        raise ValueError(f"INT4 projection dimensions must be even for {prefix}")
    return tuple(row // 2 for row in rows)


@register_mapper(CheckpointFormat.HF, "Qwen3_5ForConditionalGeneration")
@register_mapper(CheckpointFormat.HF, "Qwen3_5MoeForCausalLM")
@register_mapper(CheckpointFormat.HF, "Qwen3_5MoeForConditionalGeneration")
@register_mapper(CheckpointFormat.HF, "Qwen3_5ForCausalLM")
@register_mapper(CheckpointFormat.HF, "Qwen3_5ForConditionalGeneration")
class Qwen3_5MoeHfWeightMapper(Qwen3NextHfWeightMapper):
    """Weight mapper for Qwen3.5 MoE text checkpoints.

    Qwen3.5 and Qwen3Next share the same model architecture (Qwen3NextModel),
    but their HF checkpoint layouts differ in three ways that require extra
    handling here:

    1. Weight namespace (handled in _normalize_weight_names):
       Qwen3.5 VLM checkpoints nest text weights under model.language_model.*
       and include model.visual.* tensors.  This mapper strips the
       language_model prefix and drops vision tensors so the shared
       Qwen3NextModel can load them.

    2. Linear-attention projections (handled in _pack_split_projections):
       Qwen3Next checkpoints store pre-packed in_proj_qkvz and in_proj_ba
       tensors.  Qwen3.5 checkpoints store them as separate in_proj_qkv + z
       (or fully split q/k/v/z) and b + a tensors.  This mapper packs them
       into the grouped-interleaved layout consumed by the Qwen3Next mapper.
       INT4 projections are concatenated directly in per-rank dense order,
       preserving the two output channels stored in each byte.
       For FP8_BLOCK_SCALES, the mapper dequantizes excluded QKVZ projections
       to BF16. Unsharded QKVZ projections can retain block FP8.
       For MIXED_PRECISION
       checkpoints and global FP8 checkpoints with per-tensor FP8 in_proj, the projections are
       requantized onto one shared scale and kept FP8
       (_requantize_linear_attn_fp8_qkvz), falling back to bf16 dequant
       (_dequantize_linear_attn_fp8_per_tensor) when the fused module has no
       FP8 quant entry.  For NVFP4 in_proj projections, block weight_scale
       tensors are packed alongside the rows while input_scale and
       weight_scale_2 must match across the split projections and are kept
       once under the fused key.

    3. MoE expert tensors (handled in handle_special_instance_module):
       Qwen3.5 BF16 checkpoints store fused gate_up_proj/down_proj per expert
       in transposed orientation [E, 2*I, H] vs TRT-LLM's [E, H, 2*I].
       Qwen3.5 FP8 checkpoints store vanilla gate_proj/up_proj/down_proj per
       expert.  This mapper detects which layout is present, transposes fused
       tensors, renames keys, and sets the matching MoEWeightLoadingMode.
    """

    _SPLIT_PROJ_PATTERN = re.compile(r"^(.*\.linear_attn)\.in_proj_(qkv|q|k|v|z|b|a)\.(.+)$")
    _DENSE_MLP_PATTERN = re.compile(
        r"^((?:model|mtp)\.layers\.\d+\.mlp)\.(gate_proj|up_proj|down_proj|gate_up_proj)(\..+)$"
    )

    def __init__(self) -> None:
        super().__init__()
        self._partial_split_weights: dict[str, object] = {}
        self._update_weights_active = False

    def begin_update_weights(self) -> None:
        """Start a new incremental update and discard stale staging state."""
        self._partial_split_weights.clear()
        self._update_weights_active = True

    def finalize_update_weights(self) -> None:
        """Reject incomplete BF16 projection groups before transforms run."""
        if self._partial_split_weights:
            pending = sorted(self._partial_split_weights)
            self.abort_update_weights()
            preview = ", ".join(pending[:8])
            if len(pending) > 8:
                preview += f", ... ({len(pending)} tensors total)"
            raise RuntimeError(
                "Cannot finalize Qwen3.5 weight update with incomplete "
                f"linear-attention projection groups: {preview}"
            )
        self._update_weights_active = False

    def abort_update_weights(self) -> None:
        """Discard tensors retained for an incomplete incremental update."""
        self._partial_split_weights.clear()
        self._update_weights_active = False

    def cleanup(self) -> None:
        """Release staged tensors and references held by the base mapper."""
        self.abort_update_weights()
        super().cleanup()

    def _stage_partial_split_projections(self, weights: dict, quant_algo: QuantAlgo | None) -> dict:
        """Emit complete QKVZ and BA groups from incremental input.

        Packed broadcast boundaries are byte based and may split projections
        that must be fused before the normal Qwen3Next mapping runs. Retain
        those tensors on each inference rank until their complete fusion group
        is available. Block-FP8 QKVZ tensors are dequantized into the temporary
        BF16 runtime representation, so their weights and scales must be
        released together. Non-projection tensors pass through immediately.
        """
        if not self._update_weights_active:
            self.begin_update_weights()

        ready_weights = {}
        for name, tensor in weights.items():
            if self._SPLIT_PROJ_PATTERN.match(name) is None:
                ready_weights[name] = tensor
                continue
            if name in self._partial_split_weights:
                raise RuntimeError(f"Duplicate Qwen3.5 partial weight received: {name}")
            self._partial_split_weights[name] = tensor

        grouped_names = defaultdict(dict)
        for name in self._partial_split_weights:
            match = self._SPLIT_PROJ_PATTERN.match(name)
            assert match is not None
            prefix, projection_name, suffix = match.groups()
            grouped_names[(prefix, suffix)][projection_name] = name

        consumed_names = set()
        for (prefix, suffix), names in grouped_names.items():
            if quant_algo == QuantAlgo.FP8_BLOCK_SCALES and suffix == "weight_scale_inv":
                # DeepSeek-format block scales must be emitted with the FP8
                # weights that consume them below.
                continue

            qkvz_names = {"qkv", "q", "k", "v", "z"} & names.keys()
            if "qkv" in qkvz_names:
                required = {"qkv", "z"}
            elif qkvz_names:
                required = {"q", "k", "v", "z"}
            else:
                required = set()
            if required and required.issubset(names):
                required_names = [names[key] for key in required]
                requires_block_scales = (
                    quant_algo == QuantAlgo.FP8_BLOCK_SCALES
                    and suffix == "weight"
                    and any(
                        self._partial_split_weights[name].dtype == torch.float8_e4m3fn
                        for name in required_names
                    )
                )
                if requires_block_scales:
                    scale_names = grouped_names.get((prefix, "weight_scale_inv"), {})
                    if required.issubset(scale_names):
                        consumed_names.update(required_names)
                        consumed_names.update(scale_names[key] for key in required)
                else:
                    consumed_names.update(required_names)

            required_ba = {"b", "a"}
            if required_ba.issubset(names):
                consumed_names.update(names[key] for key in required_ba)

        for name in consumed_names:
            ready_weights[name] = self._partial_split_weights.pop(name)
        return ready_weights

    def _normalize_weight_names(self, weights: dict) -> dict:
        normalized_weights = {}
        for key, tensor in weights.items():
            if key.startswith("model.visual."):
                continue
            if key.startswith("model.language_model."):
                key = "model." + key[len("model.language_model.") :]
            normalized_weights[key] = tensor
        return normalized_weights

    def _normalize_fp8_block_scale_names(self, weights: dict, quant_algo) -> tuple[dict, bool]:
        # modelopt fp8_pb_wo stores weight_scale shaped [blocks_out, 1, blocks_in, 1].
        # squeeze to [blocks_out, blocks_in] and rename to weight_scale_inv.
        # Returns is_modelopt_pb_wo=True so caller can keep modelopt's native FP8 path.

        is_modelopt_pb_wo = False
        if quant_algo != QuantAlgo.FP8_BLOCK_SCALES:
            return weights, is_modelopt_pb_wo

        remapped_weights = {}
        for key, tensor in weights.items():
            if key.endswith(".weight_scale"):
                if tensor.ndim == 4:
                    assert tensor.shape[1] == 1 and tensor.shape[-1] == 1, (
                        f"Expected scale shape [*, 1, *, 1] for {key}, got {tuple(tensor.shape)}"
                    )
                    tensor = tensor.squeeze(1).squeeze(-1)
                    # Rename so downstream packing and linear-attn dequant can
                    # detect 2D-block scales by suffix alone.
                    key = key[: -len("weight_scale")] + "weight_scale_inv"
                    is_modelopt_pb_wo = True
            if key in remapped_weights:
                raise ValueError(f"Duplicate remapped key found: {key}")
            remapped_weights[key] = tensor
        return remapped_weights, is_modelopt_pb_wo

    def handle_special_instance_module(
        self,
        module: nn.Module,
        module_name: str,
        module_weights: dict,
        allow_partial_loading: bool = False,
    ) -> None:
        if is_moe_weight_owner(module):
            config = self.config.pretrained_config
            # ModelOpt FP8/NVFP4 checkpoints store per-expert split projections
            # ("<e>.gate_proj.weight" + scales). Some preliminary ModelOpt
            # exports additionally leave the original HF bf16 stacked fused
            # tensors ("gate_up_proj"/"down_proj", shape [E, ...]) in a layer
            # (observed in layer 0). When the per-expert tensors are present,
            # those stacked tensors are redundant and must be ignored -- the
            # quantized per-expert path takes precedence; otherwise the bf16
            # stacked weights get misrouted into the fused path and crash the
            # quantized loader.
            per_expert_pattern = re.compile(r"^\d+\.(?:gate_proj|up_proj|down_proj)\.")
            has_per_expert_tensors = any(per_expert_pattern.match(name) for name in module_weights)
            has_stacked_expert_tensors = any(
                name in ("gate_up_proj", "down_proj") and getattr(value, "ndim", None) == 3
                for name, value in module_weights.items()
            )
            uses_fused_expert_tensors = has_stacked_expert_tensors and not has_per_expert_tensors

            def _stacked_in_linear_orientation(name: str, value) -> bool:
                # Qwen3.5 BF16 checkpoints stack experts in nn.Linear
                # orientation: gate_up_proj [E, 2I, H] ([gate; up] blocked
                # along dim 1) and down_proj [E, H, I].
                if getattr(value, "ndim", None) != 3:
                    return False
                if name == "gate_up_proj":
                    return value.shape[-2] == 2 * config.moe_intermediate_size and (
                        value.shape[-1] == config.hidden_size
                    )
                return value.shape[-2] == config.hidden_size and (
                    value.shape[-1] == config.moe_intermediate_size
                )

            # nn.Linear-orientation stacks already match the destination
            # w3_w1/w2 layouts, so unfuse them into zero-copy per-expert views
            # for the VANILLA loader. The previous FUSED_GATE_UP_PROJ path
            # materialized a transposed copy of the WHOLE stack here (~97% of
            # the 397B checkpoint's bytes) only for the loader to transpose
            # each expert straight back -- a pure round trip. Stacks in any
            # other orientation (e.g. HF batched-matmul [E, H, 2I]) keep the
            # FUSED path, which expects that layout natively.
            # Guard: only unfuse pure weight(+bias) stacks. A hypothetical
            # stacked QUANTIZED checkpoint would carry scale tensors under the
            # fused names; unfusing the weights while leaving those stacked
            # would silently drop the scales in VANILLA mode (which looks up
            # "{e}.w1.weight_scale" etc.), so keep such inputs on the FUSED
            # path unchanged. No known Qwen3.5 checkpoint hits this today --
            # ModelOpt exports are per-expert -- this is purely defensive.
            has_stacked_scales = any("scale" in name for name in module_weights)
            unfuse_to_vanilla = (
                uses_fused_expert_tensors
                and not has_stacked_scales
                and all(
                    _stacked_in_linear_orientation(name, value)
                    for name, value in module_weights.items()
                    if name in ("gate_up_proj", "down_proj") and getattr(value, "ndim", None) == 3
                )
            )

            updated_module_weights = {}
            for weight_name, weight_value in module_weights.items():
                if has_per_expert_tensors and weight_name in ("gate_up_proj", "down_proj"):
                    continue
                if unfuse_to_vanilla and weight_name == "gate_up_proj":
                    for expert_id in range(weight_value.shape[0]):
                        gate, up = weight_value[expert_id].chunk(2, dim=0)
                        updated_module_weights[f"{expert_id}.w1.weight"] = gate
                        updated_module_weights[f"{expert_id}.w3.weight"] = up
                    continue
                if unfuse_to_vanilla and weight_name == "down_proj":
                    for expert_id in range(weight_value.shape[0]):
                        updated_module_weights[f"{expert_id}.w2.weight"] = weight_value[expert_id]
                    continue
                if (
                    unfuse_to_vanilla
                    and weight_name == "gate_up_proj.bias"
                    and (weight_value.ndim == 2)
                ):
                    for expert_id in range(weight_value.shape[0]):
                        gate_bias, up_bias = weight_value[expert_id].chunk(2, dim=0)
                        updated_module_weights[f"{expert_id}.w1.bias"] = gate_bias
                        updated_module_weights[f"{expert_id}.w3.bias"] = up_bias
                    continue
                if (
                    unfuse_to_vanilla
                    and weight_name == "down_proj.bias"
                    and (weight_value.ndim == 2)
                ):
                    for expert_id in range(weight_value.shape[0]):
                        updated_module_weights[f"{expert_id}.w2.bias"] = weight_value[expert_id]
                    continue
                if weight_name == "gate_up_proj" and weight_value.ndim == 3:
                    if weight_value.shape[-2] == 2 * config.moe_intermediate_size and (
                        weight_value.shape[-1] == config.hidden_size
                    ):
                        weight_value = weight_value.transpose(-1, -2).contiguous()
                elif weight_name == "down_proj" and weight_value.ndim == 3:
                    if weight_value.shape[-2] == config.hidden_size and (
                        weight_value.shape[-1] == config.moe_intermediate_size
                    ):
                        weight_value = weight_value.transpose(-1, -2).contiguous()
                if uses_fused_expert_tensors:
                    new_weight_name = weight_name.replace("scale_inv", "weight_scale")
                else:
                    # Rename per-expert projections to match MoE loader expectations.
                    # This includes all associated scales: weight_scale, weight_scale_2,
                    # and input_scale (for NVFP4/W4A16_NVFP4 with static activation quant).
                    # E.g., "gate_proj.input_scale" → "w1.input_scale"
                    new_weight_name = (
                        weight_name.replace("gate_proj", "w1")
                        .replace("up_proj", "w3")
                        .replace("down_proj", "w2")
                    )
                updated_module_weights[new_weight_name] = weight_value
            module.weight_loading_mode = (
                MoEWeightLoadingMode.VANILLA
                if (unfuse_to_vanilla or not uses_fused_expert_tensors)
                else MoEWeightLoadingMode.FUSED_GATE_UP_PROJ
            )
            module.load_weights(
                weights=[updated_module_weights], allow_partial_loading=allow_partial_loading
            )
            return
        return super().handle_special_instance_module(
            module, module_name, module_weights, allow_partial_loading=allow_partial_loading
        )

    def _pack_projection_tensor(self, tensors: list[torch.Tensor], num_groups: int) -> torch.Tensor:
        reference_shape = tensors[0].shape[1:]
        for tensor in tensors:
            assert tensor.shape[1:] == reference_shape, (
                f"Expected matching trailing dims while packing projections, got "
                f"{tensors[0].shape} and {tensor.shape}"
            )
            assert tensor.shape[0] % num_groups == 0, (
                f"Projection with shape {tensor.shape} is not divisible by {num_groups} groups"
            )

        reshaped = [
            tensor.reshape(num_groups, tensor.shape[0] // num_groups, *reference_shape)
            for tensor in tensors
        ]
        return torch.cat(reshaped, dim=1).reshape(-1, *reference_shape).contiguous()

    def _split_qkv_tensor(
        self, tensor: torch.Tensor, expected_q: int, expected_v: int
    ) -> tuple[torch.Tensor, ...]:
        expected_total = expected_q * 2 + expected_v
        assert tensor.shape[0] == expected_total, (
            f"Expected packed qkv projection with leading dim {expected_total}, got {tensor.shape}"
        )
        return torch.split(tensor, [expected_q, expected_q, expected_v], dim=0)

    def _split_qkv_scale_tensor(
        self, tensor: torch.Tensor, expected_q: int, expected_v: int
    ) -> tuple[torch.Tensor, ...]:
        expected_q_blocks = math.ceil(expected_q / _FP8_2D_BLOCK_SIZE)
        expected_v_blocks = math.ceil(expected_v / _FP8_2D_BLOCK_SIZE)
        expected_total_blocks = expected_q_blocks * 2 + expected_v_blocks
        assert tensor.shape[0] == expected_total_blocks, (
            f"Expected packed qkv scale tensor with leading dim {expected_total_blocks}, "
            f"got {tensor.shape}"
        )
        return torch.split(tensor, [expected_q_blocks, expected_q_blocks, expected_v_blocks], dim=0)

    def _dequantize_fp8_block_scale_weight(
        self, weight: torch.Tensor, weight_scale_inv: torch.Tensor
    ) -> torch.Tensor:
        rows, cols = weight.shape
        expanded_scales = (
            weight_scale_inv.to(torch.float32)
            .repeat_interleave(_FP8_2D_BLOCK_SIZE, dim=0)
            .repeat_interleave(_FP8_2D_BLOCK_SIZE, dim=1)[:rows, :cols]
        )
        target_dtype = getattr(self.config.pretrained_config, "torch_dtype", torch.bfloat16)
        if target_dtype is None:
            target_dtype = torch.bfloat16
        return (weight.to(torch.float32) * expanded_scales).to(target_dtype).contiguous()

    @staticmethod
    def validate_qkvz_mapping(mapping: Mapping) -> None:
        """The GDN projection and its scale rows must stay on the same rank."""
        attn_tp_size = 1 if mapping.enable_attention_dp else mapping.tp_size
        if attn_tp_size != 1:
            raise ValueError(
                f"Block-FP8 in_proj_qkvz requires attention TP=1, got {attn_tp_size}. "
                "Remove the model_kwargs.quantization_config override or keep in_proj_qkvz "
                "in modules_to_not_convert."
            )

    def _prepare_linear_attn_fp8_qkvz(self, weights: dict) -> dict:
        """Retain TP1 block-FP8 QKVZ only when the resolved config requests it."""
        updated_weights = dict(weights)
        for name in list(weights):
            if not name.endswith(".linear_attn.in_proj_qkvz.weight"):
                continue
            scale_name = name.replace(".weight", ".weight_scale_inv")
            if scale_name not in weights:
                continue
            module_name = name.removesuffix(".weight")
            if not self.config.quant_config.is_module_excluded_from_quantization(module_name):
                self.validate_qkvz_mapping(self.config.mapping)
                continue
            updated_weights[name] = self._dequantize_fp8_block_scale_weight(
                weights[name], weights[scale_name]
            )
            updated_weights.pop(scale_name, None)
        return updated_weights

    def _qkvz_uses_quant_algo(self, prefix: str, quant_algo: QuantAlgo) -> bool:
        name = f"{prefix}.in_proj_qkvz"
        qc = self.config.quant_config
        if qc.quant_algo == quant_algo and not qc.is_module_excluded_from_quantization(name):
            return True
        qcd = getattr(self.config, "quant_config_dict", None) or {}
        fused_cfg = qcd.get(name)
        return fused_cfg is not None and fused_cfg.quant_algo == quant_algo

    def _requantize_linear_attn_fp8_qkvz(self, weights: dict) -> dict:
        """Requantize split per-tensor FP8 in_proj projections onto one scale.

        When the fused ``in_proj_qkvz`` module uses FP8, either through the
        global quant config or an entry synthesized by
        _normalize_qwen35_quant_config_dict, keep the split per-tensor FP8
        weights instead of dequantizing to bf16: rescale each projection onto
        the max ``weight_scale`` so the packed fused weight shares a single
        per-tensor scale, drop the per-projection scalar scales (they must not
        reach _pack_split_projections), and emit fused ``weight_scale`` /
        ``input_scale`` keys -- the same key set out_proj already loads
        through the per-tensor FP8 Linear path.

        Projections handled here lose their scale keys, so the bf16 fallback
        (_dequantize_linear_attn_fp8_per_tensor) skips them.  Prefixes without
        a fused FP8 quant entry are left untouched for that fallback.
        """
        proj_pattern = re.compile(r"^(.*\.linear_attn)\.in_proj_(qkv|q|k|v|z)\.weight$")
        grouped_names = defaultdict(dict)
        for name in weights:
            match = proj_pattern.match(name)
            if match is not None:
                grouped_names[match.group(1)][match.group(2)] = name

        updated_weights = dict(weights)
        drop_keys = set()
        for prefix, projs in grouped_names.items():
            if not self._qkvz_uses_quant_algo(prefix, QuantAlgo.FP8):
                continue
            weight_scales = {}
            input_scales = []
            for proj, weight_name in projs.items():
                weight = weights[weight_name]
                weight = weight[...] if not isinstance(weight, torch.Tensor) else weight
                scale = weights.get(f"{prefix}.in_proj_{proj}.weight_scale")
                # The fused module is built FP8 (quant config entry above), so
                # the checkpoint must actually provide FP8 weights + scales --
                # loading bf16 into it would fail later with a worse error.
                assert scale is not None and weight.dtype == torch.float8_e4m3fn, (
                    f"quant config declares FP8 for {prefix}.in_proj_qkvz but "
                    f"{weight_name} is {weight.dtype} (weight_scale "
                    f"{'missing' if scale is None else 'present'})"
                )
                weight_scales[proj] = (
                    scale[...] if not isinstance(scale, torch.Tensor) else scale
                ).to(torch.float32)
                input_scale = weights.get(f"{prefix}.in_proj_{proj}.input_scale")
                if input_scale is not None:
                    input_scales.append(
                        (
                            input_scale[...]
                            if not isinstance(input_scale, torch.Tensor)
                            else input_scale
                        ).to(torch.float32)
                    )
                updated_weights[weight_name] = weight
            assert input_scales, f"missing input_scale for {prefix}.in_proj_qkvz"

            fused_weight_scale = torch.stack(list(weight_scales.values())).max()
            for proj, weight_scale in weight_scales.items():
                if not torch.equal(weight_scale, fused_weight_scale):
                    weight_name = projs[proj]
                    weight = updated_weights[weight_name]
                    updated_weights[weight_name] = (
                        (weight.to(torch.float32) * (weight_scale / fused_weight_scale))
                        .to(torch.float8_e4m3fn)
                        .contiguous()
                    )
                drop_keys.add(f"{prefix}.in_proj_{proj}.weight_scale")
                drop_keys.add(f"{prefix}.in_proj_{proj}.input_scale")
            updated_weights[f"{prefix}.in_proj_qkvz.weight_scale"] = fused_weight_scale.reshape([])
            updated_weights[f"{prefix}.in_proj_qkvz.input_scale"] = (
                torch.stack(input_scales).max().reshape([])
            )

        if not drop_keys:
            return weights
        return {name: value for name, value in updated_weights.items() if name not in drop_keys}

    def _dequantize_linear_attn_fp8_per_tensor(self, weights: dict) -> dict:
        """Dequantize ModelOpt per-tensor FP8 linear-attn in_proj weights to bf16.

        ModelOpt MIXED_PRECISION checkpoints store the split linear-attention
        input projections (in_proj_qkv / in_proj_z, the fully-split q/k/v
        variants, and the in_proj_b / in_proj_a gate projections) as per-tensor
        FP8: an FP8 ``weight`` plus scalar ``weight_scale`` / ``input_scale``.
        This is the bf16 fallback for projections that
        _requantize_linear_attn_fp8_qkvz did not keep FP8 (no fused FP8 quant
        entry, incomplete projection sets, and the in_proj_b / in_proj_a gate
        projections whose fused in_proj_ba stays unquantized): the fused names
        do not match the per-projection quant config entries, so we dequantize
        to bf16 here -- mirroring _dequantize_linear_attn_fp8_qkvz for the
        block-scale path -- and drop the now-unused scalar scales.  This also
        keeps the scalar scales out of _pack_split_projections, which only knows
        how to split [out, ...] weight/bias tensors and would index shape[0] on
        a 0-d scalar.  in_proj_b / in_proj_a are included because
        _SPLIT_PROJ_PATTERN packs them too, so their scalar scales would
        otherwise reach _pack_split_projections and hit that 0-d failure.

        out_proj is intentionally left untouched: it keeps its name through
        packing, matches its FP8 quant config entry, and loads via the normal
        FP8 path.
        """
        target_dtype = getattr(self.config.pretrained_config, "torch_dtype", torch.bfloat16)
        if target_dtype is None:
            target_dtype = torch.bfloat16

        qcd = getattr(self.config, "quant_config_dict", None) or {}
        proj_pattern = re.compile(r"^((.*\.linear_attn)\.in_proj_(?:qkv|q|k|v|z|b|a))\.weight$")
        drop_keys = set()
        dequantized = {}
        for name, value in weights.items():
            match = proj_pattern.match(name)
            if match is None:
                continue
            # Per-channel FP8 qkv/z stay FP8; _pack_split_projections packs weights and scales.
            fused_cfg = qcd.get(f"{match.group(2)}.in_proj_qkvz")
            if (
                fused_cfg is not None
                and fused_cfg.quant_algo == QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN
                and not match.group(1).endswith(("_b", "_a"))
            ):
                continue
            scale_name = match.group(1) + ".weight_scale"
            scale = weights.get(scale_name)
            if scale is None:
                continue
            weight = value[...] if not isinstance(value, torch.Tensor) else value
            if weight.dtype != torch.float8_e4m3fn:
                continue
            scale = scale[...] if not isinstance(scale, torch.Tensor) else scale
            # Per-row scales broadcast across columns.
            if scale.dim() == 1:
                scale = scale[:, None]
            dequantized[name] = (
                (weight.to(torch.float32) * scale.to(torch.float32)).to(target_dtype).contiguous()
            )
            drop_keys.add(scale_name)
            drop_keys.add(match.group(1) + ".input_scale")

        if not dequantized:
            return weights

        return {
            name: dequantized.get(name, value)
            for name, value in weights.items()
            if name not in drop_keys
        }

    def _pack_split_projections(self, weights: dict, dense_layout: bool = False) -> dict:
        config = self.config.pretrained_config
        num_k_groups = config.linear_num_key_heads
        num_v_heads = config.linear_num_value_heads
        assert num_v_heads % num_k_groups == 0, (
            f"linear_num_value_heads ({num_v_heads}) must be divisible by "
            f"linear_num_key_heads ({num_k_groups})"
        )

        pack_projection_tensor = self._pack_projection_tensor
        num_groups = num_k_groups
        if dense_layout:
            mapping = self.config.mapping
            num_groups = 1 if mapping.enable_attention_dp else mapping.tp_size
            pack_projection_tensor = concatenate_weights_by_tp_rank

        grouped_weights = defaultdict(dict)
        packed_weights = {}

        for name, tensor in weights.items():
            match = self._SPLIT_PROJ_PATTERN.match(name)
            if match is None:
                packed_weights[name] = tensor
                continue
            prefix, projection_name, suffix = match.groups()
            grouped_weights[(prefix, suffix)][projection_name] = tensor

        expected_q = config.linear_key_head_dim * config.linear_num_key_heads
        expected_v = config.linear_value_head_dim * config.linear_num_value_heads
        expected_ba = config.linear_num_value_heads

        for (prefix, suffix), tensors in grouped_weights.items():
            # NVFP4 block scales follow weight rows, but the fused Linear has
            # only one input scale and one global weight scale.
            nvfp4_scalar = suffix in (
                "input_scale",
                "weight_scale_2",
            ) and self._qkvz_uses_quant_algo(prefix, QuantAlgo.NVFP4)
            if nvfp4_scalar or (dense_layout and suffix == "pre_quant_scale"):
                for projection, keys in (
                    ("qkvz", ("qkv", "z") if "qkv" in tensors else ("q", "k", "v", "z")),
                    ("ba", ("b", "a")),
                ):
                    if not set(keys) & tensors.keys():
                        continue
                    if missing := set(keys) - tensors.keys():
                        raise ValueError(
                            f"Cannot fuse {prefix}.in_proj_{projection}.{suffix}: "
                            f"missing scales for {sorted(missing)}"
                        )
                    scales = [
                        tensors[key]
                        if isinstance(tensors[key], torch.Tensor)
                        else tensors[key][...]
                        for key in keys
                    ]
                    if nvfp4_scalar:
                        if projection != "qkvz" or any(scale.numel() != 1 for scale in scales):
                            raise ValueError(
                                f"Invalid NVFP4 {suffix} for {prefix}.in_proj_{projection}"
                            )
                        scales = [scale.reshape(()) for scale in scales]
                    elif any(scale.shape != (config.hidden_size,) for scale in scales):
                        raise ValueError(
                            f"Expected pre_quant_scale shape ({config.hidden_size},) for {prefix}"
                        )
                    if not all(torch.equal(scales[0], scale) for scale in scales[1:]):
                        raise ValueError(
                            f"Cannot fuse {prefix}.in_proj_{projection}: {suffix} values "
                            "must be identical; export with shared scales"
                        )
                    packed_name = f"{prefix}.in_proj_{projection}.{suffix}"
                    if packed_name in packed_weights:
                        raise ValueError(f"Packed projection {packed_name} already exists")
                    packed_weights[packed_name] = scales[0]
                continue
            # `weight_scale_inv` (loaded by FP8BlockScalesLinearMethod) is the
            # only suffix stored in 2D-block format [ceil(out/block_size), ceil(in/block_size)];
            # INT4 weights pack two output channels per byte; their scales and
            # biases retain the logical output dimension.
            if suffix == "weight_scale_inv":
                row_q = math.ceil(expected_q / _FP8_2D_BLOCK_SIZE)
                row_v = math.ceil(expected_v / _FP8_2D_BLOCK_SIZE)
                row_ba = math.ceil(expected_ba / _FP8_2D_BLOCK_SIZE)
                split_packed_qkv = self._split_qkv_scale_tensor
            else:
                row_q, row_v, row_ba = expected_q, expected_v, expected_ba
                split_packed_qkv = self._split_qkv_tensor

            qkvz_keys = {"qkv", "q", "k", "v", "z"} & tensors.keys()
            if qkvz_keys:
                if (
                    dense_layout
                    and suffix == "weight"
                    and any(tensors[key].dtype in (torch.uint8, torch.int8) for key in qkvz_keys)
                ):
                    row_q, row_v = _check_packed_int4(tensors, qkvz_keys, (row_q, row_v), prefix)
                if "qkv" in tensors:
                    missing = {"qkv", "z"} - tensors.keys()
                    assert not missing, (
                        f"Missing split projections {sorted(missing)} for {prefix}.{suffix}"
                    )
                    split_q, split_v = (
                        (expected_q, expected_v) if suffix == "weight_scale_inv" else (row_q, row_v)
                    )
                    q_tensor, k_tensor, v_tensor = split_packed_qkv(
                        tensors["qkv"], split_q, split_v
                    )
                else:
                    missing = {"q", "k", "v", "z"} - tensors.keys()
                    assert not missing, (
                        f"Missing split projections {sorted(missing)} for {prefix}.{suffix}"
                    )
                    q_tensor = tensors["q"]
                    k_tensor = tensors["k"]
                    v_tensor = tensors["v"]

                assert q_tensor.shape[0] == row_q
                assert k_tensor.shape[0] == row_q
                assert v_tensor.shape[0] == row_v
                assert tensors["z"].shape[0] == row_v

                packed_name = f"{prefix}.in_proj_qkvz.{suffix}"
                assert packed_name not in packed_weights, (
                    f"Packed projection {packed_name} already exists"
                )
                packed_weights[packed_name] = pack_projection_tensor(
                    [q_tensor, k_tensor, v_tensor, tensors["z"]], num_groups
                )

            ba_keys = {"b", "a"} & tensors.keys()
            if ba_keys:
                missing = {"b", "a"} - tensors.keys()
                assert not missing, (
                    f"Missing split projections {sorted(missing)} for {prefix}.{suffix}"
                )

                if suffix == "weight":
                    if dense_layout and any(
                        tensors[key].dtype in (torch.uint8, torch.int8) for key in ba_keys
                    ):
                        (row_ba,) = _check_packed_int4(tensors, ba_keys, (row_ba,), prefix)
                    assert tensors["b"].shape[0] == row_ba
                    assert tensors["a"].shape[0] == row_ba

                packed_name = f"{prefix}.in_proj_ba.{suffix}"
                assert packed_name not in packed_weights, (
                    f"Packed projection {packed_name} already exists"
                )
                packed_weights[packed_name] = pack_projection_tensor(
                    [tensors["b"], tensors["a"]], num_groups
                )

        return packed_weights

    # E2M1 (FP4) code -> value lookup table (sign in the high bit).
    _E2M1_VALUES = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]

    def _dequantize_lm_head_nvfp4(self, weights: dict) -> dict:
        """Dequantize a ModelOpt NVFP4 ``lm_head`` to bf16.

        TRT-LLM's LMHead always allocates a plain (unquantized) weight, so an
        NVFP4-quantized ``lm_head`` (uint8 packed weight + FP8 per-group
        ``weight_scale`` + FP32 ``weight_scale_2``) cannot be loaded as-is.
        ModelOpt MIXED_PRECISION checkpoints sometimes quantize ``lm_head``;
        dequantize it here and drop the scales so it loads through the normal
        bf16 path (``lm_head`` is also force-excluded from quantization in
        ``_normalize_qwen35_exclude_modules``).
        """
        # When the quantized LMHead path is enabled, the normalizer keeps an
        # NVFP4 "lm_head" entry in quant_config_dict and the module is built
        # quantized -- the NVFP4 Linear loads the packed weight + scales
        # directly, so skip the dequant.
        qcd = getattr(self.config, "quant_config_dict", None) or {}
        if "lm_head" in qcd:
            return weights

        weight = weights.get("lm_head.weight")
        block_scale = weights.get("lm_head.weight_scale")
        global_scale = weights.get("lm_head.weight_scale_2")
        if weight is None or block_scale is None or global_scale is None:
            return weights
        weight = weight[...] if not isinstance(weight, torch.Tensor) else weight
        if weight.dtype != torch.uint8:
            return weights

        block_scale = (
            block_scale[...] if not isinstance(block_scale, torch.Tensor) else block_scale
        ).to(torch.float32)
        global_scale = (
            global_scale[...] if not isinstance(global_scale, torch.Tensor) else global_scale
        ).to(torch.float32)
        target_dtype = getattr(self.config.pretrained_config, "torch_dtype", torch.bfloat16)
        if target_dtype is None:
            target_dtype = torch.bfloat16

        lut = torch.tensor(self._E2M1_VALUES, dtype=torch.float32)
        out_features, packed_in = weight.shape
        in_features = packed_in * 2
        # Per-group scale = block_scale (fp8) * global_scale (fp32); the block
        # width (16, or 32 for weight-only exports) follows from the scale shape.
        num_groups = block_scale.shape[-1]
        assert in_features % num_groups == 0, (
            f"lm_head weight_scale has {num_groups} groups for {in_features} inputs"
        )
        scale = (block_scale * global_scale).reshape(-1, num_groups, 1).expand(out_features, -1, -1)
        # Decode both nibbles with one lookup. Limit temporary FP32 values and
        # integer indices to a row chunk of the vocabulary-sized output head.
        packed_bytes = torch.arange(256)
        pairs = torch.stack((lut[packed_bytes & 0x0F], lut[packed_bytes >> 4]), dim=-1)
        dequantized = torch.empty((out_features, in_features), dtype=target_dtype)
        rows_per_chunk = 1024
        for start in range(0, out_features, rows_per_chunk):
            rows = slice(start, start + rows_per_chunk)
            packed_rows = weight[rows]
            indices = packed_rows.reshape(-1).to(torch.int32)
            values = pairs.index_select(0, indices).view(len(packed_rows), num_groups, -1)
            values.mul_(scale[rows])
            dequantized[rows].copy_(values.flatten(1))

        drop = {"lm_head.weight_scale", "lm_head.weight_scale_2", "lm_head.input_scale"}
        result = {k: v for k, v in weights.items() if k not in drop}
        result["lm_head.weight"] = dequantized
        return result

    def _remap_dense_mlp_weights(self, weights: dict) -> dict:
        """Insert extra .mlp. into dense MLP weight keys.

        _DenseMlpAdapter wraps GatedMLP as self.mlp, so named_modules() reports
        model|mtp.layers.N.mlp.mlp.* while the checkpoint has model|mtp.layers.N.mlp.*.
        """
        remapped_weights = {}
        for name, tensor in weights.items():
            match = self._DENSE_MLP_PATTERN.match(name)
            if match:
                remapped_weights[f"{match.group(1)}.mlp.{match.group(2)}{match.group(3)}"] = tensor
            else:
                remapped_weights[name] = tensor
        return remapped_weights

    def preprocess_weights(self, weights: dict, allow_partial_loading: bool = False) -> dict:
        is_consumable = isinstance(weights, ConsumableWeightsDict)
        quant_algo = self.config.quant_config.quant_algo

        normalized_weights = self._normalize_weight_names(weights)
        if allow_partial_loading:
            normalized_weights = self._stage_partial_split_projections(
                normalized_weights, quant_algo
            )
        normalized_weights, is_modelopt_pb_wo = self._normalize_fp8_block_scale_names(
            normalized_weights, quant_algo
        )

        # ModelOpt MIXED_PRECISION and global FP8 checkpoints can store split
        # linear-attn in_proj weights with per-tensor FP8 scales.  When the
        # fused in_proj_qkvz module is FP8, requantize the split projections
        # onto one shared scale; dequantize any remaining FP8 projections to
        # bf16 so scalar scales don't reach _pack_split_projections.
        if quant_algo in (QuantAlgo.MIXED_PRECISION, QuantAlgo.FP8):
            normalized_weights = self._requantize_linear_attn_fp8_qkvz(normalized_weights)
            normalized_weights = self._dequantize_linear_attn_fp8_per_tensor(normalized_weights)

        # TRT-LLM's LMHead is always bf16; dequantize an NVFP4 lm_head so it
        # loads through the unquantized path.
        if quant_algo in (QuantAlgo.MIXED_PRECISION, QuantAlgo.NVFP4):
            normalized_weights = self._dequantize_lm_head_nvfp4(normalized_weights)

        dense_layout = quant_algo == QuantAlgo.W4A16_AWQ
        if dense_layout:
            # Apply MTP renaming and non-projection transforms while in_proj
            # tensors are still split. The inherited mapper passes those
            # through, so the directly fused result is not permuted again.
            normalized_weights = super().preprocess_weights(
                normalized_weights, allow_partial_loading=allow_partial_loading
            )
        packed_weights = self._pack_split_projections(normalized_weights, dense_layout=dense_layout)
        if quant_algo == QuantAlgo.FP8_BLOCK_SCALES and not is_modelopt_pb_wo:
            packed_weights = self._prepare_linear_attn_fp8_qkvz(packed_weights)

        if not getattr(self.config.pretrained_config, "num_experts", 0):
            packed_weights = self._remap_dense_mlp_weights(packed_weights)

        processed_weights = packed_weights
        if not dense_layout:
            processed_weights = super().preprocess_weights(
                packed_weights, allow_partial_loading=allow_partial_loading
            )
        if is_consumable and not isinstance(processed_weights, ConsumableWeightsDict):
            return ConsumableWeightsDict(processed_weights)
        return processed_weights


@register_mapper("HF", "PplxDeciderForDecision")
class PplxDeciderHfWeightMapper(Qwen3_5MoeHfWeightMapper):
    """Map the native pplx-decider backbone and readout namespaces."""

    def _normalize_weight_names(self, weights: dict) -> dict:
        normalized_weights = {}
        for key, tensor in weights.items():
            if key == "weight":
                key = "readout.weight"
            elif key.startswith("language_model."):
                key = "model." + key[len("language_model.") :]
            elif key.startswith("visual."):
                # The composite checkpoint carries a bare-prefixed vision tower;
                # it is not part of the text-only decision model. The superclass
                # drops the "model.visual." form, so skip this one here.
                continue
            normalized_weights[key] = tensor
        return super()._normalize_weight_names(normalized_weights)
