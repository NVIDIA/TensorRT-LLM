# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared weight table for Ergo MXFP4 on SM103.

One `W` per weight role, carrying its shape, checkpoint source, dtype and load-time transform,
declared at this rank's share. Every share is computed once, in `dims`, from the engine's
`Mapping`. Checkpoint tensors are HF `[out, in]` row-major unless noted.

* **Attention heads** are split over the attention TP group. `wqkv` packs
  `[q heads; k heads; v heads]` along its rows: a rank holds its share of the 64 q heads and of
  the 8 kv heads (16 and 2 at TP 4, 8 and 1 at TP 8), and the matching `wo` input columns.
  At TP 16 adjacent ranks hold four queries each and replicate the corresponding KV head.
  The q and k norms are per head dimension (`[head_dim]`) and replicated.

* **Routed experts** use EP. Each rank reads the expert IDs in
  `[expert_offset, expert_offset + local_experts)` from the checkpoint.
  Replicas add slots for the left neighbor's experts: static replicas hold its whole window,
  online replicas fewer slots that start with the window's last experts.
  Each window includes the up and down projections, their scales and the expert output norm scales.
  Each expert runs on one rank because its output needs normalization before the route sum.

* **Shared and dense projections** partition intermediate channels. The up projection
  takes a rank's output rows and the down projection takes the corresponding input columns.
  Attention TP uses the same rank layout for both. DEP16 generation may partition the shared
  expert over a pair of ranks while retaining the full dense layer on each rank.

* Everything else is replicated: the fp32 embedding, every norm and residual scale and the
  router. lm_head is the shell's, vocab-parallel under TP; `load` slices it to whatever the
  shell built.

Dtypes follow the checkpoint: fp32 for the embedding, norms, residual scales and router bias,
bf16 for the GEMM weights (the router kernel among them), uint8 for the MXFP4 experts.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, cast

import torch
import torch.nn as nn

from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

from .ops.moe.ergo_mxfp4_experts import kernel_scales, kernel_weights

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Protocol

    from tensorrt_llm._torch.configs.ergo import ErgoConfig

    from .core import ErgoDecoder, ErgoModel

    _Transform = Callable[[torch.Tensor, ErgoDecoder], torch.Tensor]

    class _Weight(Protocol):
        """Both a lazy checkpoint handle and a materialized tensor support row slicing."""

        def __getitem__(self, rows: slice, /) -> torch.Tensor: ...

    class _Checkpoint(Protocol):
        def __contains__(self, name: str, /) -> bool: ...
        def __getitem__(self, name: str, /) -> _Weight: ...
        def keys(self) -> Iterable[str]: ...


#: Which layers carry a weight.
ALL_LAYERS = "all"
DENSE_LAYERS = "dense"  # the leading layers whose feed-forward is one dense ReLU2 block
MOE_LAYERS = "moe"


@dataclass(frozen=True)
class W:
    """One weight role: what it is, where its bytes come from, what happens on the way.

    `shape` takes the dimension bundle and returns the declared shape at this rank's share.
    `src` is a checkpoint key template, with `{p}` standing for the layer prefix.
    `layers` says which layers carry this weight, or `None` for a weight that is not per-layer.
    `window` returns the index applied to the lazy checkpoint tensor before it is read, so a
    rank reads only its share from disk. `None` reads the whole tensor.
    `transform` runs on the tensor that was read, on the destination's device.
    """

    name: str
    shape: Callable[[SimpleNamespace], tuple[int, ...]]
    src: str
    dtype: torch.dtype | None = None
    layers: str | None = ALL_LAYERS
    window: Callable[[SimpleNamespace], slice | _ExpertWindows] | None = None
    transform: _Transform | None = None

    def layer_indices(self, d: SimpleNamespace) -> list[int] | None:
        """The layers this weight exists on, or None if it is not per-layer."""
        if self.layers is None:
            return None
        if self.layers == DENSE_LAYERS:
            return list(range(d.num_dense))
        if self.layers == MOE_LAYERS:
            return list(range(d.num_dense, d.num_layers))
        return list(range(d.num_layers))


def _qkv_rows(t: torch.Tensor, core: ErgoDecoder) -> torch.Tensor:
    """`wqkv` `[(Hq + 2 Hkv) * hd, H]` -> this rank's `[q_local; k_local; v_local]` rows."""
    d = core.dims
    q_all, kv_all = d.heads_q_total * d.head_dim, d.heads_kv_total * d.head_dim
    if t.shape[0] != q_all + 2 * kv_all:
        raise ValueError(
            f"the qkv projection has {t.shape[0]} rows; the config's heads need "
            f"{q_all} + 2 x {kv_all}"
        )
    q = t[d.attn_tp_rank * d.q_width : (d.attn_tp_rank + 1) * d.q_width]
    k0 = d.kv_head_offset * d.head_dim
    k = t[q_all + k0 : q_all + k0 + d.kv_width]
    v = t[q_all + kv_all + k0 : q_all + kv_all + k0 + d.kv_width]
    return torch.cat([q, k, v], dim=0).contiguous()


def _o_cols(t: torch.Tensor, core: ErgoDecoder) -> torch.Tensor:
    """`wo` `[H, Hq * hd]` -> this rank's input columns."""
    d = core.dims
    return t[:, d.attn_tp_rank * d.q_width : (d.attn_tp_rank + 1) * d.q_width].contiguous()


def _transpose(t: torch.Tensor, core: ErgoDecoder) -> torch.Tensor:
    """`[in, out]` -> `[out, in]`, row-major."""
    return t.t().contiguous()


def _dense_down_cols(t: torch.Tensor, core: ErgoDecoder) -> torch.Tensor:
    """`down` `[H, dense_inter]` -> this rank's input columns."""
    return t[:, _share(core.dims, core.dims.dense_local)].contiguous()


def _shared_up_rows(t: torch.Tensor, core: ErgoDecoder) -> torch.Tensor:
    """`shared_up_proj` `[H, shared_inter]` (in, out) -> this rank's units, `[shared_local, H]`."""
    return t[:, _shared_slice(core.dims)].t().contiguous()


def _shared_slice(d: SimpleNamespace) -> slice:
    start = d.shared_rank * d.shared_local
    return slice(start, start + d.shared_local)


def _share(d: SimpleNamespace, width: int) -> slice:
    """This attention-TP rank's contiguous share of a dimension split into `width`-wide parts."""
    return slice(d.attn_tp_rank * width, (d.attn_tp_rank + 1) * width)


def _kernel_weights(t: torch.Tensor, core: ErgoDecoder) -> torch.Tensor:
    return kernel_weights(t)


def _kernel_scales(t: torch.Tensor, core: ErgoDecoder) -> torch.Tensor:
    return kernel_scales(t)


@dataclass(frozen=True)
class _ExpertWindows:
    owner: slice
    # None: the decode placement fills the replica slots with copies while serving.
    replica: slice | None


def _expert_window(d: SimpleNamespace) -> slice | _ExpertWindows:
    owner = slice(d.expert_offset, d.expert_offset + d.local_experts)
    if d.replica_offset is None:
        return owner if d.local_slots == d.local_experts else _ExpertWindows(owner, None)
    end = d.replica_offset + d.local_experts
    return _ExpertWindows(owner, slice(end - (d.local_slots - d.local_experts), end))


class ErgoMxfp4Weights:
    """Ergo / MXFP4 routed experts / sm_103 / default.

    The table, and the passes over it: `dims` computes this rank's share, `declare` allocates
    every weight the table names at that share, `manifest` maps checkpoint keys onto them,
    `load` fills them. `declare` and `manifest` share one "which parameters exist" decision
    (`_targets`), so they cannot disagree about a weight.
    """

    FP32 = torch.float32
    U8 = torch.uint8

    WEIGHTS: tuple[W, ...] = (
        W("embed", lambda d: (d.vocab, d.hidden), "tok_embeddings.weight", FP32, layers=None),
        W("final_norm", lambda d: (d.hidden,), "norm.weight", FP32, layers=None),
        # --- attention
        W("norm1", lambda d: (d.hidden,), "{p}.attention_norm.weight", FP32),
        W(
            "qkv",
            lambda d: (d.q_width + 2 * d.kv_width, d.hidden),
            "{p}.attention.wqkv.weight",
            transform=_qkv_rows,
        ),
        W("q_norm", lambda d: (d.head_dim,), "{p}.attention.q_norm.weight", FP32),
        W("k_norm", lambda d: (d.head_dim,), "{p}.attention.k_norm.weight", FP32),
        W("o", lambda d: (d.hidden, d.q_width), "{p}.attention.wo.weight", transform=_o_cols),
        W("post_attn_norm", lambda d: (d.hidden,), "{p}.post_attention_norm.weight", FP32),
        W("post_attn_scale", lambda d: (d.hidden,), "{p}.post_attention_residual.scale", FP32),
        # --- feed-forward, every layer
        W("norm2", lambda d: (d.hidden,), "{p}.ffn_norm.weight", FP32),
        W("post_ffn_norm", lambda d: (d.hidden,), "{p}.post_ffn_norm.weight", FP32),
        W("post_ffn_scale", lambda d: (d.hidden,), "{p}.post_ffn_residual.scale", FP32),
        # --- feed-forward, the leading dense layers
        W(
            "dense_up",
            lambda d: (d.dense_local, d.hidden),
            "{p}.feed_forward.up.weight",
            layers=DENSE_LAYERS,
            window=lambda d: _share(d, d.dense_local),
        ),
        W(
            "dense_down",
            lambda d: (d.hidden, d.dense_local),
            "{p}.feed_forward.down.weight",
            layers=DENSE_LAYERS,
            transform=_dense_down_cols,
        ),
        # --- feed-forward, the MoE layers
        # The checkpoint stores the router kernel [in, out]; loaded [out, in] for the GEMM op.
        W(
            "router",
            lambda d: (d.num_experts, d.hidden),
            "{p}.feed_forward.gate_kernel",
            layers=MOE_LAYERS,
            transform=_transpose,
        ),
        W(
            "router_bias",
            lambda d: (d.num_experts,),
            "{p}.feed_forward.router_bias",
            FP32,
            layers=MOE_LAYERS,
        ),
        W(
            "fc1_w",
            lambda d: (d.local_slots, d.inter, d.hidden // 2),
            "{p}.feed_forward.up_proj",
            U8,
            layers=MOE_LAYERS,
            window=_expert_window,
            transform=_kernel_weights,
        ),
        W(
            "fc1_s",
            lambda d: (d.local_slots, d.inter, d.hidden // 32),
            "{p}.feed_forward.up_proj_scale",
            U8,
            layers=MOE_LAYERS,
            window=_expert_window,
            transform=_kernel_scales,
        ),
        W(
            "fc2_w",
            lambda d: (d.local_slots, d.hidden, d.inter // 2),
            "{p}.feed_forward.down_proj",
            U8,
            layers=MOE_LAYERS,
            window=_expert_window,
            transform=_kernel_weights,
        ),
        W(
            "fc2_s",
            lambda d: (d.local_slots, d.hidden, d.inter // 32),
            "{p}.feed_forward.down_proj_scale",
            U8,
            layers=MOE_LAYERS,
            window=_expert_window,
            transform=_kernel_scales,
        ),
        W(
            "expert_norm",
            lambda d: (d.local_slots, d.hidden),
            "{p}.feed_forward.expert_output_norm.scale",
            FP32,
            layers=MOE_LAYERS,
            window=_expert_window,
        ),
        # The checkpoint stores the shared expert's projections [in, out]
        # (`x @ shared_up @ shared_down`). They are loaded [out, in], like every other GEMM
        # weight here, because the GEMM op reads its second operand as a transposed view.
        W(
            "shared_up",
            lambda d: (d.shared_local, d.hidden),
            "{p}.feed_forward.shared_up_proj",
            layers=MOE_LAYERS,
            transform=_shared_up_rows,
        ),
        W(
            "shared_down",
            lambda d: (d.hidden, d.shared_local),
            "{p}.feed_forward.shared_down_proj",
            layers=MOE_LAYERS,
            window=_shared_slice,
            transform=_transpose,
        ),
        W(
            "shared_norm",
            lambda d: (d.hidden,),
            "{p}.feed_forward.shared_expert_output_norm.scale",
            FP32,
            layers=MOE_LAYERS,
        ),
    )

    def dims(
        self, core: ErgoDecoder, shared_group: list[int] | None = None, decode_replicas: int = 0
    ) -> SimpleNamespace:
        """Every per-rank width, from the config and the engine's Mapping. `decode_replicas` empty
        expert slots per rank follow its own experts."""
        cfg = cast("ErgoConfig", core.model_config.pretrained_config)
        m = core.model_config.mapping
        # Under attention DP a rank holds all attention heads.
        attention_dp = bool(m.enable_attention_dp)
        attn_tp = 1 if attention_dp else m.tp_size
        assert cfg.num_attention_heads % attn_tp == 0, (
            f"num_attention_heads {cfg.num_attention_heads} does not split over attention TP "
            f"{attn_tp}"
        )
        # Each pair of adjacent TP16 ranks reads one complete KV head.
        replicate_kv = attn_tp == 16 and cfg.num_key_value_heads == 8
        assert replicate_kv or cfg.num_key_value_heads % attn_tp == 0, (
            f"num_key_value_heads {cfg.num_key_value_heads} does not split over attention TP "
            f"{attn_tp}; replicating kv heads is not implemented for this layout"
        )
        assert cfg.num_experts % m.moe_ep_size == 0, (
            f"num_experts {cfg.num_experts} does not split over MoE EP {m.moe_ep_size}"
        )
        shared_tp = len(shared_group) if shared_group else attn_tp
        assert cfg.shared_intermediate_size % shared_tp == 0, (
            f"shared_intermediate_size {cfg.shared_intermediate_size} does not split over "
            f"{shared_tp} shared expert ranks"
        )
        assert cfg.first_dense_intermediate_size % attn_tp == 0, (
            f"first_dense_intermediate_size {cfg.first_dense_intermediate_size} does not split "
            f"over attention TP {attn_tp}"
        )
        heads_q = cfg.num_attention_heads // attn_tp
        heads_kv = 1 if replicate_kv else cfg.num_key_value_heads // attn_tp
        tp_rank = 0 if attention_dp else m.tp_rank
        kv_head_offset = tp_rank // 2 if replicate_kv else tp_rank * heads_kv
        if replicate_kv:
            assert heads_q * 2 * cfg.num_key_value_heads == cfg.num_attention_heads
        local_experts = cfg.num_experts // m.moe_ep_size
        # Routing admits standard EPLB only, whose extra slots replicate the left neighbor's experts.
        balancer = core.model_config.moe_load_balancer
        replicas, online = 0, False
        if isinstance(balancer, MoeLoadBalancerConfig):
            replicas = balancer.num_slots // m.moe_ep_size - local_experts
            online = balancer.layer_updates_per_iter > 0
        assert not (replicas and decode_replicas), (
            "the decode placement's replica slots do not combine with other expert replicas"
        )
        return SimpleNamespace(
            num_layers=cfg.num_hidden_layers,
            num_dense=cfg.num_dense_blocks,
            hidden=cfg.hidden_size,
            head_dim=cfg.head_dim,
            heads_q_total=cfg.num_attention_heads,
            heads_kv_total=cfg.num_key_value_heads,
            attn_tp=attn_tp,
            attn_tp_rank=tp_rank,
            kv_head_offset=kv_head_offset,
            heads_q=heads_q,
            heads_kv=heads_kv,
            q_width=heads_q * cfg.head_dim,
            kv_width=heads_kv * cfg.head_dim,
            num_experts=cfg.num_experts,
            top_k=cfg.num_experts_per_tok,
            local_experts=local_experts,
            local_slots=local_experts + replicas + decode_replicas,
            replica_offset=((m.moe_ep_rank - 1) % m.moe_ep_size) * local_experts
            if replicas
            else None,
            # The decode target moves the replicas while serving.
            online_replicas=online,
            decode_replicas=decode_replicas,
            expert_offset=m.moe_ep_rank * local_experts,
            inter=cfg.moe_intermediate_size,
            shared_local=cfg.shared_intermediate_size // shared_tp,
            shared_rank=shared_group.index(m.rank) if shared_group else tp_rank,
            dense_local=cfg.first_dense_intermediate_size // attn_tp,
            vocab=cfg.vocab_size,
            dtype=core.model_config.torch_dtype,
        )

    def declare(self, d: SimpleNamespace) -> nn.ParameterDict:
        """Allocate every weight the table declares, at this rank's share.

        Meta-init intercepts `torch.empty` here -- real CUDA storage arrives when the engine
        materializes the registry.
        """
        w = nn.ParameterDict()
        for entry in self.WEIGHTS:
            dtype = entry.dtype or d.dtype
            for key, _, _ in self._targets(entry, d):
                w[key] = nn.Parameter(
                    torch.empty(*entry.shape(d), dtype=dtype), requires_grad=False
                )
        return w

    def _targets(self, entry: W, d: SimpleNamespace) -> list[tuple[str, int | None, str]]:
        """`[(param key, layer index | None, checkpoint layer prefix), ...]`.

        One place decides which parameters an entry declares, so `declare` and `manifest`
        cannot disagree about whether a weight exists.
        """
        layers = entry.layer_indices(d)
        if layers is None:
            return [(entry.name, None, "")]
        return [(f"l{i}_{entry.name}", i, f"layers.{i}") for i in layers]

    def manifest(self, core: ErgoDecoder) -> dict[str, tuple[str, W]]:
        """param key -> (checkpoint key, table entry)."""
        d = core.dims
        rows: dict[str, tuple[str, W]] = {}
        for entry in self.WEIGHTS:
            for key, _, prefix in self._targets(entry, d):
                rows[key] = (entry.src.format(p=prefix), entry)
        return rows

    def load(self, model: ErgoModel, weights: _Checkpoint) -> None:
        """Fill every declared weight from the checkpoint, and lm_head.

        A windowed entry indexes the lazy checkpoint tensor before reading, so a rank reads only
        its own slice: its experts of an expert stack, its share of a projection split over TP.
        An entry without a window is read whole; lm_head is filled below.
        """
        core = model.model
        d = core.dims
        manifest = self.manifest(core)
        consumed: set[str] = set()

        def fill(
            param: torch.Tensor, ckpt_key: str, window: slice | None, transform: _Transform | None
        ) -> None:
            if ckpt_key not in weights:
                raise ValueError(f"checkpoint key missing: {ckpt_key}")
            dst = param.data
            # Indexing materializes the lazy slice.
            src = weights[ckpt_key][window if window is not None else slice(None)]
            src = src.to(dst.device, non_blocking=True)
            if transform is not None:
                src = transform(src, core)
            if dst.shape != src.shape:
                raise ValueError(
                    f"checkpoint tensor {ckpt_key} has shape {tuple(src.shape)}; this rank's "
                    f"share is {tuple(dst.shape)}"
                )
            if src.dtype != dst.dtype:
                raise ValueError(
                    f"checkpoint tensor {ckpt_key} has dtype {src.dtype}; the ModelCore "
                    f"holds it as {dst.dtype}"
                )
            dst.copy_(src, non_blocking=True)
            consumed.add(ckpt_key)

        assert set(manifest.keys()) == set(core.w.keys()), (
            "manifest/parameter drift",
            set(manifest.keys()) ^ set(core.w.keys()),
        )
        for param_key, (ckpt_key, entry) in manifest.items():
            window = entry.window(d) if entry.window is not None else None
            dst = core.w[param_key]
            if isinstance(window, _ExpertWindows):
                # Pack each window directly into its final slots without a double-width staging copy.
                fill(dst[: d.local_experts], ckpt_key, window.owner, entry.transform)
                if window.replica is not None:
                    fill(dst[d.local_experts :], ckpt_key, window.replica, entry.transform)
            else:
                fill(dst, ckpt_key, window, entry.transform)
        # The transforms leave temporaries in the allocator's cache.
        torch.cuda.empty_cache()

        # The shell builds lm_head vocab-parallel under TP; take the rows it built. A vocab
        # that does not split evenly leaves zero rows at the end of the last shard, as the
        # built-in LMHead pads them.
        lm_head = model.lm_head.weight
        rows = lm_head.shape[0]
        vocab = d.vocab
        tp_rank = 0 if rows == vocab else core.model_config.mapping.tp_rank
        start = tp_rank * rows
        if rows != vocab and rows * core.model_config.mapping.tp_size < vocab:
            raise ValueError(
                f"the LM head holds {rows} rows a rank over TP "
                f"{core.model_config.mapping.tp_size}, fewer than the vocabulary's {vocab}"
            )

        # This rank's vocabulary rows; none for a rank whose shard starts past the vocabulary.
        end = max(min(start + rows, vocab), start)

        def _lm_head_rows(t: torch.Tensor, core: ErgoDecoder) -> torch.Tensor:
            # Only the rows past the vocabulary are padding: a checkpoint with fewer rows
            # than the vocabulary would leave a token a zero row.
            if t.shape[0] != end - start:
                raise ValueError(
                    f"checkpoint tensor output.weight has {t.shape[0]} of the vocabulary's "
                    f"rows {start} to {end}: it holds fewer rows than the vocabulary's {vocab}"
                )
            t = t.to(lm_head.dtype)
            if t.shape[0] == rows:
                return t.contiguous()
            out = torch.zeros(rows, t.shape[1], dtype=t.dtype, device=t.device)
            out[: t.shape[0]] = t
            return out

        fill(lm_head, "output.weight", slice(start, end), _lm_head_rows)

        torch.cuda.synchronize()
        # Every key in this checkpoint is one the table names; nothing is meant to be left
        # untouched, on any rank.
        leftover = set(weights.keys()) - consumed
        if leftover:
            raise ValueError(f"unconsumed checkpoint keys: {sorted(leftover)[:8]}")


MODEL_WEIGHTS = ErgoMxfp4Weights()
