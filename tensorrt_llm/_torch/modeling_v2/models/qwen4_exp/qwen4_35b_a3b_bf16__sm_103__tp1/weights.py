# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight table and loader: Qwen4-35B-A3B (BF16) / sm_103 / tp1.

One `W` per weight role (shape from the config, checkpoint source, dtype, load-time
transform); `Qwen435bA3bBf16Weights` unrolls the table into declaration, manifest and load.

**Checkpoint.** Every tensor is BF16 as stored (no `quantization_config`), except the PLE
block's three int64 hash tensors. Storage stays the checkpoint's: HF `[out, in]` and one
parameter per checkpoint tensor. Fused GEMM operands, the routed backend's FC1/FC2 relayout
and fp32 copies of norm or gating weights are for `modeling.py` to derive after load. There
is no `model.language_model.norm.weight`: the stack-final hyper-connection mixer is the final
norm. The routed experts are stored fused, all experts of a layer in one tensor:
`experts.gate_up_proj` `[E, 2 * I, H]` (each expert's `gate_proj` rows, then its `up_proj`
rows) and `experts.down_proj` `[E, H, I]`; they keep that layout.

**One rank.** The target serves tp1 only, so every weight is whole: no head, expert or
vocabulary cut.

Load-time transforms: `A_log` and `dt_bias` are stored BF16 and held in fp32, exactly widened,
as the built-in loader holds them. The PLE n-gram table's 128 shards are contiguous row
chunks; they are concatenated into one `[rows, ple_head_dim]` table (the hash emits global
rows), device-resident like the built-in's at tp1, whose height is the hash's padded id
space derived from the config (`ngram_head_vocab`) and checked against the checkpoint's per-head
offsets and vocabulary sizes before the table is filled.

Parameters (`core.w`, an `nn.ParameterDict`) are keyed `l{i}_<name>` for decoder layer `i`,
`l{num_hidden_layers}_mtp_<name>` for the MTP module, `l{b}_vis_<name>` for vision block `b`,
and bare names otherwise; `lm_head` is the shell's.

Not loaded: `mtp.*` without one-model MTP speculation (`unconsumed` states why). The vision
config has no deepstack layer (`deepstack_visual_indexes` is empty) and the checkpoint no
deepstack merger, so the table has none.

`load` asserts coverage both ways: every parameter written once, and every checkpoint key
consumed or named by `unconsumed`.
"""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import torch
from torch import nn

ALL_LAYERS = object()

_LM = "model.language_model"
_VISUAL = "model.visual"
_MTP = "mtp"
_MTP_LAYER = "mtp.layers.0"

#: The checkpoint's storage dtype; nothing is converted to it.
WEIGHT_DTYPE = torch.bfloat16

#: `A_log` / `dt_bias` storage: the GDN decay is computed in fp32 from them.
GATING_DTYPE = torch.float32

#: Parameter-key suffixes after which `load` empties the CUDA cache.
_RELEASE_AFTER = ("_fc1_w", "_fc2_w", "ple_table")


@dataclass(frozen=True)
class W:
    """One weight role.

    `shape(d)` is the declared shape. `src` is a key template (`{p}` is the decoder layer's
    prefix) or `(d, i) -> [(key, index), ...]`, where `index` addresses the parameter (None
    for all of it). `layers` is `ALL_LAYERS` (every decoder layer), None (not per-layer) or
    `d -> iterable[int]`. `transform(t, d)` runs on the read tensor on the parameter's device.
    `dtype` defaults to `d.dtype`.
    """

    name: str
    shape: Callable[[Any], tuple[int, ...]]
    src: str | Callable
    dtype: torch.dtype | None = None
    transform: Callable | None = None
    layers: object | None = ALL_LAYERS

    def layer_indices(self, d: SimpleNamespace) -> list[int] | None:
        if self.layers is None:
            return None
        if self.layers is ALL_LAYERS:
            return list(range(d.num_layers))
        return list(self.layers(d))

    def sources(self, d: SimpleNamespace, i: int | None, prefix: str) -> list[tuple]:
        """`[(checkpoint key, index into the param | None), ...]`."""
        if callable(self.src):
            return [tuple(row) for row in self.src(d, i)]
        return [(self.src.format(p=prefix), None)]


def _read(entry) -> torch.Tensor:
    """Materialize `entry`, a tensor or a lazy safetensors slice (`[:]` reads its bytes)."""
    return entry[:]


def _span(start: int, width: int) -> slice:
    return slice(start, start + width)


def _fp32(t: torch.Tensor, d) -> torch.Tensor:
    """BF16 -> fp32, exact."""
    return t.to(GATING_DTYPE)


# --- which layers carry a weight ---


def _attn_layers(d):
    """The full-attention layers (`i % 4 == 3` on this checkpoint)."""
    return [i for i, a in enumerate(d.is_attn) if a]


def _gdn_layers(d):
    return [i for i, a in enumerate(d.is_attn) if not a]


def _vision_blocks(d):
    """The vision tower's blocks. Keyed `l{b}_vis_*`: block `b`, not decoder layer `b`."""
    return range(d.v_depth)


def _mtp_only(d):
    """The MTP module, at its own layer index `num_hidden_layers`, only when it is loaded."""
    return [d.mtp_layer] if d.mtp_enabled else []


# --- where the bytes come from ---


def _ple(suffix):
    return lambda d, i: [(f"{_LM}.layers.{d.ple_layer}.ple.{suffix}", None)]


def _visual(suffix):
    return lambda d, i: [(f"{_VISUAL}.{suffix}", None)]


def _vision_block(suffix):
    return lambda d, i: [(f"{_VISUAL}.blocks.{i}.{suffix}", None)]


def ngram_shard_keys(d: SimpleNamespace) -> list[str]:
    """The n-gram table's shard keys, in concatenation order."""
    prefix = f"{_LM}.layers.{d.ple_layer}.ple.ple_embedding.ngram_embedding"
    return [f"{prefix}.shard_{s}.weight" for s in range(d.ple_shards)]


def _ngram_shards(d, i):
    """Shard `s` fills rows `[s * rows_per_shard, (s + 1) * rows_per_shard)` of the table."""
    rows = d.ple_rows // d.ple_shards
    return [(key, (_span(s * rows, rows),)) for s, key in enumerate(ngram_shard_keys(d))]


#: (parameter tag, checkpoint module) of the two per-layer hyper-connection gates.
_HC_MODULES = (("ahc", "attn_hyper_connection"), ("mhc", "mlp_hyper_connection"))


def _hyper_connections(tag, prefix, layers):
    """The four weights of each of a layer's two gated-residual hyper-connections."""
    out = ()
    for hc, module in _HC_MODULES:
        p = f"{prefix}.{module}"
        out += (
            W(f"{tag}{hc}_norm", lambda d: (d.stream,), f"{p}.hc_norm.weight", layers=layers),
            W(
                f"{tag}{hc}_down",
                lambda d: (d.hc_lowrank, d.stream),
                f"{p}.input_mix_weight_down.weight",
                layers=layers,
            ),
            W(
                f"{tag}{hc}_up",
                lambda d: (d.stream, d.hc_lowrank),
                f"{p}.input_mix_weight_up.weight",
                layers=layers,
            ),
            W(
                f"{tag}{hc}_inject",
                lambda d: (d.hc_count, d.stream),
                f"{p}.block_inject_weight.weight",
                layers=layers,
            ),
        )
    return out


def _mixer(tag, prefix, layers):
    """A stack-final hyper-connection mixer: a layer's gate without the injection weight."""
    return (
        W(f"{tag}_norm", lambda d: (d.stream,), f"{prefix}.hc_norm.weight", layers=layers),
        W(
            f"{tag}_down",
            lambda d: (d.hc_lowrank, d.stream),
            f"{prefix}.input_mix_weight_down.weight",
            layers=layers,
        ),
        W(
            f"{tag}_up",
            lambda d: (d.stream, d.hc_lowrank),
            f"{prefix}.input_mix_weight_up.weight",
            layers=layers,
        ),
    )


def _attention(tag, prefix, layers):
    """A gated full-attention layer and its QSA indexer.

    `q_proj` rows are `[heads, 2, head_dim]`: each head's q rows, then its output-gate rows.
    `index_qk_proj` rows are the indexer's q heads, then its kv head.
    """
    p = f"{prefix}.self_attn"
    return (
        W(f"{tag}q_w", lambda d: (2 * d.q_width, d.hidden), f"{p}.q_proj.weight", layers=layers),
        W(f"{tag}k_w", lambda d: (d.kv_width, d.hidden), f"{p}.k_proj.weight", layers=layers),
        W(f"{tag}v_w", lambda d: (d.kv_width, d.hidden), f"{p}.v_proj.weight", layers=layers),
        W(f"{tag}o_w", lambda d: (d.hidden, d.q_width), f"{p}.o_proj.weight", layers=layers),
        W(f"{tag}q_norm", lambda d: (d.head_dim,), f"{p}.q_norm.weight", layers=layers),
        W(f"{tag}k_norm", lambda d: (d.head_dim,), f"{p}.k_norm.weight", layers=layers),
        W(
            f"{tag}idx_qk_w",
            lambda d: ((d.index_heads + d.index_kv_heads) * d.index_head_dim, d.hidden),
            f"{p}.indexer.index_qk_proj.weight",
            layers=layers,
        ),
        W(
            f"{tag}idx_qn",
            lambda d: (d.index_head_dim,),
            f"{p}.indexer.q_layernorm.weight",
            layers=layers,
        ),
        W(
            f"{tag}idx_kn",
            lambda d: (d.index_head_dim,),
            f"{p}.indexer.k_layernorm.weight",
            layers=layers,
        ),
    )


def _gated_delta_net(prefix, layers):
    """A Gated-DeltaNet layer. `in_proj_qkv` and `conv1d` channels are `[q | k | v]`."""
    p = f"{prefix}.linear_attn"
    return (
        W("qkv_w", lambda d: (d.conv_dim, d.hidden), f"{p}.in_proj_qkv.weight", layers=layers),
        W("z_w", lambda d: (d.value_dim, d.hidden), f"{p}.in_proj_z.weight", layers=layers),
        W("a_w", lambda d: (d.num_v_heads, d.hidden), f"{p}.in_proj_a.weight", layers=layers),
        W("b_w", lambda d: (d.num_v_heads, d.hidden), f"{p}.in_proj_b.weight", layers=layers),
        # Stored `[conv_dim, 1, width]` (depthwise); the core takes the `[conv_dim, width]` view.
        W(
            "conv_w",
            lambda d: (d.conv_dim, 1, d.conv_kernel),
            f"{p}.conv1d.weight",
            layers=layers,
        ),
        W(
            "A_log",
            lambda d: (d.num_v_heads,),
            f"{p}.A_log",
            dtype=GATING_DTYPE,
            transform=_fp32,
            layers=layers,
        ),
        W(
            "dt_bias",
            lambda d: (d.num_v_heads,),
            f"{p}.dt_bias",
            dtype=GATING_DTYPE,
            transform=_fp32,
            layers=layers,
        ),
        W("gnorm", lambda d: (d.head_v_dim,), f"{p}.norm.weight", layers=layers),
        W("out_w", lambda d: (d.hidden, d.value_dim), f"{p}.out_proj.weight", layers=layers),
    )


def _moe(tag, prefix, layers):
    """A MoE layer: the router, the routed experts as stored, and the gated shared expert."""
    p = f"{prefix}.mlp"
    return (
        W(f"{tag}router", lambda d: (d.num_experts, d.hidden), f"{p}.gate.weight", layers=layers),
        # Expert e's rows `[0, I)` are its gate_proj, `[I, 2I)` its up_proj.
        W(
            f"{tag}fc1_w",
            lambda d: (d.num_experts, 2 * d.moe_inter, d.hidden),
            f"{p}.experts.gate_up_proj",
            layers=layers,
        ),
        W(
            f"{tag}fc2_w",
            lambda d: (d.num_experts, d.hidden, d.moe_inter),
            f"{p}.experts.down_proj",
            layers=layers,
        ),
        W(
            f"{tag}sh_gate_w",
            lambda d: (d.shared_inter, d.hidden),
            f"{p}.shared_expert.gate_proj.weight",
            layers=layers,
        ),
        W(
            f"{tag}sh_up_w",
            lambda d: (d.shared_inter, d.hidden),
            f"{p}.shared_expert.up_proj.weight",
            layers=layers,
        ),
        W(
            f"{tag}sh_down_w",
            lambda d: (d.hidden, d.shared_inter),
            f"{p}.shared_expert.down_proj.weight",
            layers=layers,
        ),
        # The shared expert's per-token sigmoid gate logit.
        W(
            f"{tag}sh_logit_w",
            lambda d: (1, d.hidden),
            f"{p}.shared_expert_gate.weight",
            layers=layers,
        ),
    )


i64 = torch.int64


class Qwen435bA3bBf16Weights:
    """`declare`, `manifest` and `load` over `WEIGHTS`.

    `declare` and `manifest` share `_targets`, so they agree on which parameters exist.
    """

    WEIGHTS: tuple[W, ...] = (
        # --- every decoder layer: two hyper-connection gates and the MoE ---
        *_hyper_connections("", "{p}", ALL_LAYERS),
        *_moe("", "{p}", ALL_LAYERS),
        # --- the gated full-attention layers and their QSA indexer ---
        *_attention("", "{p}", _attn_layers),
        # --- the Gated-DeltaNet layers ---
        *_gated_delta_net("{p}", _gdn_layers),
        # --- not per-layer: the embedding and the stack-final mixer (the final norm) ---
        W("embed", lambda d: (d.vocab, d.hidden), f"{_LM}.embed_tokens.weight", layers=None),
        *_mixer("fhc", f"{_LM}.hyper_connection_mixer", None),
        # --- PLE, on its one decoder layer ---
        W("ple_key_w", lambda d: (d.stream, d.hidden), _ple("key_proj.weight"), layers=None),
        W(
            "ple_val_w",
            lambda d: (d.ple_embed_dim, d.hidden),
            _ple("value_proj.weight"),
            layers=None,
        ),
        W("ple_nk", lambda d: (d.stream,), _ple("norm_key.weight"), layers=None),
        W("ple_nq", lambda d: (d.stream,), _ple("norm_query.weight"), layers=None),
        W("ple_nc", lambda d: (d.stream,), _ple("norm_conv.weight"), layers=None),
        W(
            "ple_conv_w",
            lambda d: (d.stream, 1, d.ple_conv_kernel),
            _ple("conv1d.weight"),
            layers=None,
        ),
        W(
            "ple_mult",
            lambda d: (d.ngram_size,),
            _ple("ple_embedding.layer_multipliers"),
            dtype=i64,
            layers=None,
        ),
        W(
            "ple_vocab",
            lambda d: (d.ngram_heads,),
            _ple("ple_embedding.ngram_heads_vocab_sizes"),
            dtype=i64,
            layers=None,
        ),
        W(
            "ple_offs",
            lambda d: (d.ngram_heads,),
            _ple("ple_embedding.ngram_heads_offsets"),
            dtype=i64,
            layers=None,
        ),
        W("ple_table", lambda d: (d.ple_rows, d.ple_head_dim), _ngram_shards, layers=None),
        # --- the vision tower: blocks, patch embedding, position table and merger ---
        W(
            "vis_patch_w",
            lambda d: (d.v_hidden, d.v_channels, d.v_tpatch, d.v_patch, d.v_patch),
            _visual("patch_embed.proj.weight"),
            layers=None,
        ),
        W("vis_patch_b", lambda d: (d.v_hidden,), _visual("patch_embed.proj.bias"), layers=None),
        W(
            "vis_pos",
            lambda d: (d.v_pos_rows, d.v_hidden),
            _visual("pos_embed.weight"),
            layers=None,
        ),
        W(
            "vis_n1_w",
            lambda d: (d.v_hidden,),
            _vision_block("norm1.weight"),
            layers=_vision_blocks,
        ),
        W("vis_n1_b", lambda d: (d.v_hidden,), _vision_block("norm1.bias"), layers=_vision_blocks),
        # `[q | k | v]` rows, each `num_heads * head_dim`.
        W(
            "vis_qkv_w",
            lambda d: (3 * d.v_hidden, d.v_hidden),
            _vision_block("attn.qkv.weight"),
            layers=_vision_blocks,
        ),
        W(
            "vis_qkv_b",
            lambda d: (3 * d.v_hidden,),
            _vision_block("attn.qkv.bias"),
            layers=_vision_blocks,
        ),
        W(
            "vis_proj_w",
            lambda d: (d.v_hidden, d.v_hidden),
            _vision_block("attn.proj.weight"),
            layers=_vision_blocks,
        ),
        W(
            "vis_proj_b",
            lambda d: (d.v_hidden,),
            _vision_block("attn.proj.bias"),
            layers=_vision_blocks,
        ),
        W(
            "vis_n2_w",
            lambda d: (d.v_hidden,),
            _vision_block("norm2.weight"),
            layers=_vision_blocks,
        ),
        W("vis_n2_b", lambda d: (d.v_hidden,), _vision_block("norm2.bias"), layers=_vision_blocks),
        W(
            "vis_fc1_w",
            lambda d: (d.v_inter, d.v_hidden),
            _vision_block("mlp.linear_fc1.weight"),
            layers=_vision_blocks,
        ),
        W(
            "vis_fc1_b",
            lambda d: (d.v_inter,),
            _vision_block("mlp.linear_fc1.bias"),
            layers=_vision_blocks,
        ),
        W(
            "vis_fc2_w",
            lambda d: (d.v_hidden, d.v_inter),
            _vision_block("mlp.linear_fc2.weight"),
            layers=_vision_blocks,
        ),
        W(
            "vis_fc2_b",
            lambda d: (d.v_hidden,),
            _vision_block("mlp.linear_fc2.bias"),
            layers=_vision_blocks,
        ),
        # The merger's norm runs before the 2x2 spatial merge, so it is `hidden` wide.
        W("vis_m_n_w", lambda d: (d.v_hidden,), _visual("merger.norm.weight"), layers=None),
        W("vis_m_n_b", lambda d: (d.v_hidden,), _visual("merger.norm.bias"), layers=None),
        W(
            "vis_m_fc1_w",
            lambda d: (d.v_merge_dim, d.v_merge_dim),
            _visual("merger.linear_fc1.weight"),
            layers=None,
        ),
        W(
            "vis_m_fc1_b",
            lambda d: (d.v_merge_dim,),
            _visual("merger.linear_fc1.bias"),
            layers=None,
        ),
        W(
            "vis_m_fc2_w",
            lambda d: (d.v_out_hidden, d.v_merge_dim),
            _visual("merger.linear_fc2.weight"),
            layers=None,
        ),
        W(
            "vis_m_fc2_b",
            lambda d: (d.v_out_hidden,),
            _visual("merger.linear_fc2.bias"),
            layers=None,
        ),
        # --- the MTP module, at layer index num_hidden_layers, only when it is loaded ---
        # A trunk full-attention layer behind a two-branch front end; keys carry no `{p}`.
        W(
            "mtp_pre_e_norm",
            lambda d: (d.hidden,),
            f"{_MTP}.pre_fc_norm_embedding.weight",
            layers=_mtp_only,
        ),
        # One norm over the whole `hc_count * hidden` residual the module takes from the trunk.
        W(
            "mtp_pre_h_norm",
            lambda d: (d.stream,),
            f"{_MTP}.pre_fc_norm_hidden.weight",
            layers=_mtp_only,
        ),
        W(
            "mtp_fc_e",
            lambda d: (d.hidden, d.hidden),
            f"{_MTP}.fc_embedding.weight",
            layers=_mtp_only,
        ),
        W(
            "mtp_fc_h",
            lambda d: (d.hidden, d.hidden),
            f"{_MTP}.fc_hidden.weight",
            layers=_mtp_only,
        ),
        *_hyper_connections("mtp_", _MTP_LAYER, _mtp_only),
        *_attention("mtp_", _MTP_LAYER, _mtp_only),
        *_moe("mtp_", _MTP_LAYER, _mtp_only),
        # The module's own stack-final mixer, its `shared_head`.
        *_mixer("mtp_fhc", f"{_MTP}.hyper_connection_mixer", _mtp_only),
    )

    def dims(self, core) -> SimpleNamespace:
        """The dimension bundle; `core.vision_config` must be set before `declare`."""
        return model_dims(
            core.model_config.pretrained_config,
            core.vision_config,
            core.model_config.mapping,
            mtp_enabled=mtp_enabled(getattr(core.model_config, "spec_config", None)),
            dtype=core.model_config.torch_dtype,
        )

    def unconsumed(self, d: SimpleNamespace, keys) -> dict[str, str]:
        """Checkpoint key -> why `load` leaves it unread.

        Computed from `d` and the key namespace, so a key of a declared weight never lands here.
        """
        if d.mtp_enabled:
            return {}
        why = "the MTP draft module: loaded only with one-model MTP speculation"
        return {k: why for k in keys if k.startswith(f"{_MTP}.")}

    def declare(self, d: SimpleNamespace) -> nn.ParameterDict:
        """Allocate every weight (meta-init intercepts `torch.empty`)."""
        w = nn.ParameterDict()
        for entry in self.WEIGHTS:
            dtype = entry.dtype or d.dtype
            for key, _, _ in self._targets(entry, d):
                w[key] = nn.Parameter(
                    torch.empty(*entry.shape(d), dtype=dtype), requires_grad=False
                )
        return w

    def _targets(self, entry: W, d: SimpleNamespace) -> list[tuple[str, int | None, str]]:
        """`[(param key, layer index | None, checkpoint layer prefix), ...]` of one entry."""
        layers = entry.layer_indices(d)
        if layers is None:
            return [(entry.name, None, "")]
        return [(f"l{i}_{entry.name}", i, f"{_LM}.layers.{i}") for i in layers]

    def manifest(self, d: SimpleNamespace) -> dict[str, list[tuple]]:
        """Param key -> `[(checkpoint key, index | None, transform | None), ...]`."""
        rows: dict[str, list[tuple]] = {}
        for entry in self.WEIGHTS:
            for key, i, prefix in self._targets(entry, d):
                rows[key] = [
                    (ckpt, index, entry.transform) for ckpt, index in entry.sources(d, i, prefix)
                ]
        return rows

    def read(self, weights, ckpt_key, transform, d, device=None) -> torch.Tensor:
        """One manifest source -> its destination's tensor, read lazily, then transformed."""
        assert ckpt_key in weights, f"checkpoint key missing: {ckpt_key}"
        src = _read(weights[ckpt_key])
        if transform is None:
            return src
        if device is not None:
            src = src.to(device, non_blocking=True)
        return transform(src, d)

    def fill(self, param: nn.Parameter, sources, weights, d: SimpleNamespace) -> set:
        """Fill `param` from its manifest rows; return the keys read.

        A source with no transform is copied straight from the checkpoint into the parameter,
        so no staging copy of it is made on the device.
        """
        consumed = set()
        for ckpt_key, index, transform in sources:
            dst = param.data if index is None else param.data[index]
            src = self.read(weights, ckpt_key, transform, d, dst.device)
            assert dst.shape == src.shape, (ckpt_key, tuple(dst.shape), tuple(src.shape))
            assert src.dtype == dst.dtype, (ckpt_key, src.dtype, dst.dtype)
            dst.copy_(src, non_blocking=True)
            consumed.add(ckpt_key)
        return consumed

    def load(self, model, weights) -> None:
        """Fill every declared parameter and assert checkpoint coverage both ways."""
        core = model.model
        d = self.dims(core)
        on_cuda = core.w["embed"].is_cuda
        check_ngram_id_space(d, weights)
        manifest = self.manifest(d)
        assert set(manifest.keys()) == set(core.w.keys()), (
            "manifest/parameter drift",
            set(manifest.keys()) ^ set(core.w.keys()),
        )
        consumed: set = set()
        for param_key, sources in manifest.items():
            consumed |= self.fill(core.w[param_key], sources, weights, d)
            if on_cuda and param_key.endswith(_RELEASE_AFTER):
                torch.cuda.empty_cache()

        # The shell owns lm_head (untied, whole at tp1).
        assert tuple(model.lm_head.weight.shape) == (d.vocab, d.hidden), (
            f"the shell built lm_head {tuple(model.lm_head.weight.shape)}; this checkpoint's "
            f"is a dense [{d.vocab}, {d.hidden}] weight"
        )
        consumed |= self.fill(model.lm_head.weight, [("lm_head.weight", None, None)], weights, d)
        # Every parameter outside `core.w` must be lm_head.
        shell = {n for n, _ in model.named_parameters() if not n.startswith("model.w.")}
        assert shell == {"lm_head.weight"}, f"unfed shell parameters: {sorted(shell)}"

        if on_cuda:
            torch.cuda.synchronize()
        leftover = set(weights.keys()) - consumed
        expected = set(self.unconsumed(d, weights.keys()))
        assert leftover == expected, (
            "checkpoint coverage: leftover keys are not exactly the ones `unconsumed` names; "
            f"unexpected {sorted(leftover - expected)[:8]}, "
            f"missed {sorted(expected - leftover)[:8]}"
        )


MODEL_WEIGHTS = Qwen435bA3bBf16Weights()


def mtp_enabled(spec_config) -> bool:
    """Whether the MTP module is loaded: one-model MTP speculation on the checkpoint's layer."""
    return spec_config is not None and spec_config.spec_dec_mode.is_mtp_one_model()


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def ngram_head_vocab(cfg, ple_index: int) -> tuple[int, ...]:
    """Each n-gram head's vocabulary: the PLE hash's primes from `ngram_vocab_size_base` on.

    Head `h` of the `ple_index`-th PLE layer takes the `(ple_index * heads + h + 1)`-th prime
    not below the base; its ids start where the previous head's end.
    """
    heads = cfg.heads_per_ngram * (cfg.ngram_size - 1)
    sizes, p = [], cfg.ngram_vocab_size_base - 1
    for _ in range((ple_index + 1) * heads):
        p += 1
        while not _is_prime(p):
            p += 1
        sizes.append(p)
    return tuple(sizes[ple_index * heads :])


def check_ngram_id_space(d: SimpleNamespace, weights) -> None:
    """Raise `ValueError` unless the checkpoint's per-head vocabulary sizes and offsets are the
    hash's (`ngram_head_vocab`): the ids the table of `d.ple_rows` rows is declared for.

    An id past the end of the table is a device-side assert that poisons the process; a
    shifted offset reads the wrong rows silently.
    """
    prefix = f"{_LM}.layers.{d.ple_layer}.ple.ple_embedding"
    vocab = [int(v) for v in _read(weights[f"{prefix}.ngram_heads_vocab_sizes"])]
    offsets = [int(v) for v in _read(weights[f"{prefix}.ngram_heads_offsets"])]
    starts = [sum(d.ple_head_vocab[:h]) for h in range(len(d.ple_head_vocab))]
    if vocab != list(d.ple_head_vocab) or offsets != starts:
        raise ValueError(
            f"the n-gram heads' vocabulary sizes {vocab} and offsets {offsets} are not the "
            f"hash's {list(d.ple_head_vocab)} and {starts}: the table of {d.ple_rows} rows is "
            "declared for those"
        )


def model_dims(cfg, vcfg, mapping, *, mtp_enabled: bool, dtype: torch.dtype) -> SimpleNamespace:
    """Every width the table declares, from the text config `cfg` and the vision config `vcfg`."""
    assert mapping.world_size == 1, f"this target is tp1; the mapping spans {mapping.world_size}"
    assert dtype == WEIGHT_DTYPE, f"the checkpoint is stored {WEIGHT_DTYPE}, the model runs {dtype}"
    ple_layers = list(cfg.ple_layer_ids)
    assert len(ple_layers) == 1, f"the table holds one PLE layer; ple_layer_ids is {ple_layers}"
    assert cfg.mtp_num_hidden_layers == 1, cfg.mtp_num_hidden_layers
    assert not vcfg.deepstack_visual_indexes, (
        f"the table has no deepstack merger; deepstack_visual_indexes is "
        f"{vcfg.deepstack_visual_indexes}"
    )
    hidden = cfg.hidden_size
    head_dim = cfg.head_dim
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    ngram_heads = cfg.heads_per_ngram * (cfg.ngram_size - 1)
    assert cfg.ple_embed_dim % ngram_heads == 0, (cfg.ple_embed_dim, ngram_heads)
    # The table's rows: the heads' id space, padded to the vocabulary divisor.
    head_vocab = ngram_head_vocab(cfg, 0)
    divisor = cfg.make_ngram_vocab_size_divisible_by
    ple_rows = -(-sum(head_vocab) // divisor) * divisor
    assert ple_rows % cfg.split_ngram_parts == 0, (ple_rows, cfg.split_ngram_parts)
    v_hidden = vcfg.hidden_size
    return SimpleNamespace(
        num_layers=cfg.num_hidden_layers,
        is_attn=[t == "full_attention" for t in cfg.layer_types],
        hidden=hidden,
        hc_count=cfg.hc_count,
        hc_lowrank=cfg.hc_lowrank,
        stream=cfg.hc_count * hidden,
        # --- gated attention and its indexer ---
        head_dim=head_dim,
        q_width=cfg.num_attention_heads * head_dim,
        kv_width=cfg.num_key_value_heads * head_dim,
        index_heads=cfg.indexer_n_heads,
        index_kv_heads=cfg.indexer_kv_heads,
        index_head_dim=cfg.indexer_head_dim,
        # --- Gated-DeltaNet ---
        num_v_heads=cfg.linear_num_value_heads,
        head_v_dim=cfg.linear_value_head_dim,
        value_dim=value_dim,
        conv_dim=2 * key_dim + value_dim,
        conv_kernel=cfg.linear_conv_kernel_dim,
        # --- MoE ---
        num_experts=cfg.num_experts,
        moe_inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        vocab=cfg.vocab_size,
        # --- PLE: `ple_layer_ids` counts from one ---
        ple_layer=ple_layers[0] - 1,
        ple_embed_dim=cfg.ple_embed_dim,
        ple_conv_kernel=cfg.ple_conv_kernel_size,
        ngram_size=cfg.ngram_size,
        ngram_heads=ngram_heads,
        ple_head_dim=cfg.ple_embed_dim // ngram_heads,
        ple_shards=cfg.split_ngram_parts,
        ple_head_vocab=head_vocab,
        ple_rows=ple_rows,
        # --- vision ---
        v_depth=vcfg.depth,
        v_hidden=v_hidden,
        v_inter=vcfg.intermediate_size,
        v_channels=vcfg.in_channels,
        v_tpatch=vcfg.temporal_patch_size,
        v_patch=vcfg.patch_size,
        v_pos_rows=vcfg.num_position_embeddings,
        v_merge_dim=v_hidden * vcfg.spatial_merge_size**2,
        v_out_hidden=vcfg.out_hidden_size,
        # --- MTP ---
        mtp_enabled=mtp_enabled,
        mtp_layer=cfg.num_hidden_layers,
        dtype=dtype,
    )
