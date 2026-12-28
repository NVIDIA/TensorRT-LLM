# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-local tensor windows shared by the text decoder weight loaders."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

_PREFIX = "model.language_model."
_MTP_PREFIX = _PREFIX + "mtp.layers.0."


def excluded_prefixes(mtp_enabled: bool) -> tuple[str, ...]:
    prefixes = ("model.vision_tower.", "model.multi_modal_projector.", "model.video_patch_conv.")
    return prefixes if mtp_enabled else (*prefixes, _PREFIX + "mtp.")


def _fp32(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.float()


def _squeeze_conv(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.squeeze(1)


def row_window(start: int, width: int) -> tuple[slice]:
    return (slice(start, start + width),)


def col_window(start: int, width: int) -> tuple[slice, slice]:
    return (slice(None), slice(start, start + width))


def block_columns(window: tuple[Any, ...], elements_per_block: int) -> tuple[Any, ...]:
    """Map a row or column shard to the equivalent window in a packed matrix."""
    if not window or len(window) == 1:
        return window
    rows, cols = window
    if cols.step not in (None, 1) or any(
        bound is not None and bound % elements_per_block for bound in (cols.start, cols.stop)
    ):
        raise ValueError(f"Cannot shard {cols} on {elements_per_block}-element boundaries")
    start = None if cols.start is None else cols.start // elements_per_block
    stop = None if cols.stop is None else cols.stop // elements_per_block
    return rows, slice(start, stop)


def output_head_entry(core: Any, head: torch.Tensor) -> list[tuple[Any, ...]]:
    local_vocab = head.shape[0]
    vocab_size = getattr(core, "vocab_size", None)
    if vocab_size is None:
        vocab_size = core.w["embed"].shape[0]
    if local_vocab * core.tp_size != vocab_size:
        raise ValueError("The vocabulary must divide evenly across the output projection ranks.")
    return [
        (
            "lm_head.weight",
            row_window(core.slices["tp_rank"] * local_vocab, local_vocab),
            None,
            None,
        )
    ]


def check_checkpoint_keys(
    weights: Mapping[str, Any],
    expected: set[str],
    *,
    mtp_enabled: bool,
    all_expected: set[str] | None = None,
) -> None:
    # MV2-EXCEPTION(routing): the loader first exposes the checkpoint's tensor-name set;
    # compare it with the deployment plan here before reading tensor contents.
    ignored = excluded_prefixes(mtp_enabled)
    provided = {key for key in weights if not key.startswith(ignored)}
    if all_expected is not None:
        missing = sorted(expected - provided)
        extra = sorted(provided - all_expected)
        if missing or extra:
            raise ValueError(
                f"Checkpoint manifest mismatch: missing {missing[:8]}, extra {extra[:8]}"
            )
        return
    if expected != provided:
        missing, extra = sorted(expected - provided), sorted(provided - expected)
        raise ValueError(f"Checkpoint manifest mismatch: missing {missing[:8]}, extra {extra[:8]}")


def copy_checked(target: torch.Tensor, source: torch.Tensor, key: str) -> None:
    # MV2-EXCEPTION(routing): tensor shapes and dtypes are known only after reading weights;
    # reject incompatible checkpoint contents here before copying them.
    if source.shape != target.shape or source.dtype != target.dtype:
        raise ValueError(
            f"{key}: expected {target.shape} {target.dtype}, got {source.shape} {source.dtype}"
        )
    target.copy_(source, non_blocking=True)


def expert_ids(selection: slice | Iterable[int]) -> Iterable[int]:
    return range(selection.start, selection.stop) if isinstance(selection, slice) else selection


def load_unquantized(
    target: torch.Tensor, entries: Sequence[tuple[Any, ...]], weights: Mapping[str, Any]
) -> None:
    for key, window, rows, transform in entries:
        if window and isinstance(window[0], (list, tuple)):
            for slot, expert in enumerate(window[0]):
                copy_checked(target[slot], weights[key][(expert, *window[1:])], key)
            continue
        source = weights[key][window or (slice(None),)]
        if transform is not None:
            source = transform(source)
        copy_checked(target if rows is None else target[rows], source, key)


def build_manifest(core: Any, *, full_model: bool = False) -> dict[str, list[tuple[Any, ...]]]:
    """Map parameters to checkpoint keys, source windows, destination rows and transforms."""
    r = core.slices["tp_rank"]
    expert_rank = core.slices["moe_ep_rank"]
    moe_tp_rank = core.slices["moe_tp_rank"]
    tp = core.tp_size
    nh = core.gdp_heads
    hv_l = core.gdp_v
    hd, di = core.head_dim, core.index_dim

    # Each rank takes the same head window from every Householder slot.
    conv_sections = core.gdp_conv_sections
    projection_sections = [hv_l, *conv_sections, *([nh] * (core.m + 1))]

    def segment_windows(
        key: str,
        widths: Sequence[int],
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> list[tuple[Any, ...]]:
        windows = []
        offset = 0
        for width in widths:
            source = row_window(offset * tp + r * width, width)
            windows.append((key, source, row_window(offset, width), transform))
            offset += width
        return windows

    def connection(i: int, conn: str, ckpt: str) -> dict:
        p = f"{_PREFIX}layers.{i}.{ckpt}."
        return {
            f"l{i}_{conn}_read": [(p + "read_logit", None, None, None)],
            f"l{i}_{conn}_write": [(p + "write_logit", None, None, None)],
            f"l{i}_{conn}_retain": [(p + "retention_logit", None, None, None)],
        }

    def attention(dst: str, a: str) -> dict:
        q_w, kv_w = core.heads_q * hd, core.heads_kv * hd
        # KV heads split like the query heads when there are at least tp of
        # them; otherwise adjacent ranks replicate a single KV head.
        kv_src = (r * core.heads_kv_global // tp) * hd
        return {
            f"{dst}qkv": [
                (a + "q_proj.weight", row_window(r * q_w, q_w), row_window(0, q_w), None),
                (a + "k_proj.weight", row_window(kv_src, kv_w), row_window(q_w, kv_w), None),
                (a + "v_proj.weight", row_window(kv_src, kv_w), row_window(q_w + kv_w, kv_w), None),
            ],
            f"{dst}o": [(a + "o_proj.weight", col_window(r * q_w, q_w), None, None)],
            # The indexer's one query and one key head, replicated like the KV head.
            **(
                {
                    f"{dst}idx": [
                        (a + "indexer.q_proj.weight", None, row_window(0, di), None),
                        (a + "indexer.k_proj.weight", None, row_window(di, di), None),
                    ]
                }
                if core.index_topk is not None
                else {}
            ),
        }

    def moe(dst: str, p: str) -> dict:
        """The post-mixer norm (under block prefix `p`) and the MoE itself."""
        e = p + "moe."
        el, il, si = core.local_experts, core.expert_inter, core.shared_inter
        assignments = getattr(core, "expert_slot_ids", None)
        if assignments is None:
            assignments = {
                prefix: placement.slots.slot_experts
                for prefix, placement in core.expert_placements.items()
            }
        experts = assignments.get(dst, slice(expert_rank * el, (expert_rank + 1) * el))
        return {
            f"{dst}pre_moe_norm": [(p + "pre_moe_layernorm.weight", None, None, None)],
            f"{dst}router": [(e + "gate.weight", None, None, None)],
            f"{dst}router_bias": [(e + "gate.e_score_correction_bias", None, None, None)],
            f"{dst}fc1_latent": [(e + "fc1_latent_proj.weight", None, None, None)],
            f"{dst}fc2_norm": [(e + "fc2_norm.weight", None, None, None)],
            f"{dst}fc2_latent": [(e + "fc2_latent_proj.weight", None, None, None)],
            f"{dst}experts_up": [
                (
                    e + "experts.up_proj",
                    (
                        experts,
                        slice(moe_tp_rank * il, (moe_tp_rank + 1) * il),
                    ),
                    None,
                    None,
                )
            ],
            f"{dst}experts_down": [
                (
                    e + "experts.down_proj",
                    (
                        experts,
                        slice(None),
                        slice(moe_tp_rank * il, (moe_tp_rank + 1) * il),
                    ),
                    None,
                    None,
                )
            ],
            f"{dst}shared_up": [
                (e + "shared_experts.up_proj.weight", row_window(r * si, si), None, None)
            ],
            f"{dst}shared_down": [
                (e + "shared_experts.down_proj.weight", col_window(r * si, si), None, None)
            ],
        }

    out: dict = {}
    local_layers = range(len(core.kinds)) if full_model else getattr(core, "local_layer_ids", None)
    if local_layers is None:
        local_layers = range(len(core.kinds))
    is_first_pp = True if full_model else getattr(core, "is_first_pp", True)
    is_last_pp = True if full_model else getattr(core, "is_last_pp", True)

    for i in local_layers:
        kind = core.kinds[i]
        p = f"{_PREFIX}layers.{i}."
        out[f"l{i}_norm_in"] = [(p + "input_layernorm.weight", None, None, None)]
        if kind in ("linear_attention", "mlp"):
            out.update(connection(i, "res", "residual_connection"))
        else:
            out.update(connection(i, "mix", "mixer_residual_connection"))
            out.update(connection(i, "moe", "moe_residual_connection"))

        if kind in ("linear_attention", "shortcut_moe_gdp"):
            g = p + "mixer."
            out[f"l{i}_gdp_in"] = segment_windows(g + "in_proj.weight", projection_sections)
            out[f"l{i}_gdp_conv"] = segment_windows(
                g + "conv1d.weight", conv_sections, _squeeze_conv
            )
            out[f"l{i}_gdp_a_log"] = [(g + "A_log", row_window(r * nh, nh), None, None)]
            out[f"l{i}_gdp_dt_bias"] = [(g + "dt_bias", row_window(r * nh, nh), None, _fp32)]
            out[f"l{i}_gdp_norm"] = [(g + "norm.weight", row_window(r * hv_l, hv_l), None, None)]
            out[f"l{i}_gdp_out"] = [(g + "out_proj.weight", col_window(r * hv_l, hv_l), None, None)]

        if kind == "shortcut_moe_attn":
            out.update(attention(f"l{i}_", p + "self_attn."))

        if kind == "mlp":
            out[f"l{i}_up"] = [
                (p + "mlp.up_proj.weight", row_window(r * core.inter, core.inter), None, None)
            ]
            out[f"l{i}_down"] = [
                (p + "mlp.down_proj.weight", col_window(r * core.inter, core.inter), None, None)
            ]

        if kind in ("shortcut_moe_attn", "shortcut_moe_gdp"):
            out[f"l{i}_shortcut_read"] = [(p + "shortcut_read.logit", None, None, None)]
            out[f"l{i}_shortcut_norm"] = [(p + "shortcut_input_layernorm.weight", None, None, None)]
            out.update(moe(f"l{i}_", p))

    if core.mtp_enabled and is_last_pp:
        for name, key in (
            ("enorm", "enorm"),
            ("hnorm", "hnorm"),
            ("eh", "eh_proj"),
            ("norm_in", "block.input_layernorm"),
            ("final_norm", "final_layernorm"),
        ):
            out[f"mtp_{name}"] = [(_MTP_PREFIX + key + ".weight", None, None, None)]
        out.update(attention("mtp_", _MTP_PREFIX + "block.self_attn."))
        out.update(moe("mtp_", _MTP_PREFIX + "block."))
    if is_last_pp:
        out["readout"] = [(_PREFIX + "residual_readout.logit", None, None, None)]
        out["final_norm"] = [(_PREFIX + "norm.weight", None, None, None)]
    if is_first_pp or (core.mtp_enabled and is_last_pp):
        out["embed"] = [(_PREFIX + "embed_tokens.weight", None, None, None)]

    return out


@dataclass(frozen=True)
class WeightLayout:
    """Parameter-free rank geometry used before allocation and by weight planning."""

    slices: Mapping[str, int]
    tp_size: int
    hidden: int
    kinds: Sequence[str]
    heads_q: int
    heads_kv: int
    heads_kv_global: int
    head_dim: int
    index_dim: int
    index_topk: int | None
    gdp_heads: int
    gdp_v: int
    gdp_conv_sections: Sequence[int]
    m: int
    inter: int
    shared_inter: int
    local_experts: int
    expert_inter: int
    num_experts: int
    latent: int
    mtp_enabled: bool
    expert_slot_ids: Mapping[str, tuple[int, ...]]
    local_layer_ids: tuple[int, ...] | None = None
    is_first_pp: bool = True
    is_last_pp: bool = True

    @classmethod
    def from_config(cls, model_config: Any) -> WeightLayout:
        from .expert_placement import placement_slots

        cfg, mapping = model_config.pretrained_config, model_config.mapping
        tp = 1 if mapping.enable_attention_dp else mapping.tp_size
        spec = model_config.spec_config
        local_layer_ids = tuple(mapping.pp_layers(len(cfg.block_types)))
        slots = placement_slots(
            model_config,
            cfg.block_types,
            ("shortcut_moe_attn", "shortcut_moe_gdp"),
            cfg.n_routed_experts,
            layer_ids=local_layer_ids,
        )
        return cls(
            slices=dict(
                tp_rank=0 if mapping.enable_attention_dp else mapping.tp_rank,
                moe_ep_rank=mapping.moe_ep_rank,
                moe_tp_rank=mapping.moe_tp_rank,
            ),
            tp_size=tp,
            hidden=cfg.hidden_size,
            kinds=tuple(cfg.block_types),
            heads_q=cfg.num_attention_heads // tp,
            heads_kv=max(1, cfg.num_key_value_heads // tp),
            heads_kv_global=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            index_dim=cfg.index_head_dim,
            index_topk=cfg.index_topk,
            gdp_heads=cfg.gdp_num_heads // tp,
            gdp_v=cfg.gdp_num_heads // tp * cfg.gdp_head_dim,
            gdp_conv_sections=tuple(width // tp for width in cfg.gdp_conv_section_widths),
            m=cfg.gdp_num_householder,
            inter=cfg.intermediate_size // tp,
            shared_inter=cfg.moe_shared_expert_intermediate_size // tp,
            local_experts=cfg.n_routed_experts // mapping.moe_ep_size,
            expert_inter=cfg.moe_intermediate_size // mapping.moe_tp_size,
            num_experts=cfg.n_routed_experts,
            latent=cfg.moe_latent_size,
            mtp_enabled=spec is not None and spec.spec_dec_mode.is_mtp_eagle_one_model(),
            expert_slot_ids={prefix: value.slot_experts for prefix, value in slots.items()},
            local_layer_ids=local_layer_ids,
            is_first_pp=mapping.is_first_pp_rank(),
            is_last_pp=mapping.is_last_pp_rank(),
        )

    def matrix_shapes(self) -> dict[str, tuple[int, ...]]:
        """Logical local matrix dimensions, before quantized padding or packing."""
        out = {}

        def attention(prefix: str) -> None:
            out[prefix + "qkv"] = (
                (self.heads_q + 2 * self.heads_kv) * self.head_dim,
                self.hidden,
            )
            out[prefix + "o"] = (self.hidden, self.heads_q * self.head_dim)
            if self.index_topk is not None:
                out[prefix + "idx"] = (2 * self.index_dim, self.hidden)

        def moe(prefix: str) -> None:
            slots = len(self.expert_slot_ids.get(prefix, ())) or self.local_experts
            out.update(
                {
                    prefix + "router": (self.num_experts, self.hidden),
                    prefix + "fc1_latent": (self.latent, self.hidden),
                    prefix + "fc2_latent": (self.hidden, self.latent),
                    prefix + "experts_up": (slots, self.expert_inter, self.latent),
                    prefix + "experts_down": (slots, self.latent, self.expert_inter),
                    prefix + "shared_up": (self.shared_inter, self.hidden),
                    prefix + "shared_down": (self.hidden, self.shared_inter),
                }
            )

        local_layers = (
            self.local_layer_ids if self.local_layer_ids is not None else range(len(self.kinds))
        )
        for i in local_layers:
            kind = self.kinds[i]
            prefix = f"l{i}_"
            if kind in ("linear_attention", "shortcut_moe_gdp"):
                projected = self.gdp_v + sum(self.gdp_conv_sections) + (self.m + 1) * self.gdp_heads
                out[prefix + "gdp_in"] = (projected, self.hidden)
                out[prefix + "gdp_out"] = (self.hidden, self.gdp_v)
            if kind == "shortcut_moe_attn":
                attention(prefix)
            if kind == "mlp":
                out[prefix + "up"] = (self.inter, self.hidden)
                out[prefix + "down"] = (self.hidden, self.inter)
            if kind in ("shortcut_moe_attn", "shortcut_moe_gdp"):
                moe(prefix)
        if self.mtp_enabled and self.is_last_pp:
            out["mtp_eh"] = (self.hidden, 2 * self.hidden)
            attention("mtp_")
            moe("mtp_")
        return out
