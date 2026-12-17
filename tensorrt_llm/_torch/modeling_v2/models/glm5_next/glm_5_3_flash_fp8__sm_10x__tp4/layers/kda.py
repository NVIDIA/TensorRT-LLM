# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KDA (Kimi delta attention) layers: this rank's heads, their recurrent state and conv
windows, and the row-split ``o_proj`` partial of every row of a step.

Under tensor parallelism every tensor that feeds a head is split by this rank's heads (16 of 64
at TP4, ``H`` heads of ``hd = 128`` channels, ``D = H * hd``): the ``q`` / ``k`` / ``v``
projections and conv taps, ``b`` (beta), the up projections ``f_b`` / ``g_b`` of the low-rank
forget and output gates, ``A_log`` and ``dt_bias``. The gates' down projections ``f_a`` /
``g_a`` and the output norm are replicated, and ``o_proj`` keeps this rank's input columns, so
the layer's output is a partial the caller reduces. The checkpoint's KDA tensors are BF16 except
the FP32 ``A_log`` and ``dt_bias``, which stay FP32.

Projections. The layer's input projections are one ``[q; k; v; f_a; g_a; b]`` weight (``proj``,
the gate rows padded to a multiple of 8), of which ``qkv`` and ``fa_ga_b`` are row views:
``[q; k; v]`` gives the conv inputs, ``[f_a; g_a; b]`` both gates' low-rank inputs and the beta
logits, and one batched GEMM of its adjacent ``f_a`` / ``g_a`` columns with ``[f_b; g_b]`` gives the
forget-gate and the output-gate logits. On GB300 a generation step of at most 128 rows runs one
GEMM over ``proj``; the conv inputs and the gate inputs are column views of its output. Otherwise
the ``[q; k; v]`` and ``[f_a; g_a; b]`` GEMMs run separately, and in a CUDA-graph-captured generation
step of at most 128 rows the gate projections run on the aux stream beside the ``[q; k; v]`` GEMM.
Every projection, ``o_proj`` included, runs on ``low_m_bf16_gemm`` (its low-M kernels for
decode-sized steps, cuBLAS otherwise).

Rows of a step are packed context first, and each kind of row runs one recurrence kernel:

* context rows: ``kda_prefill_conv`` (conv + SiLU from each slot's conv history, the history
  written back), then ``kda_prefill`` from each slot's recurrent state (the persistent engine
  route; slots of fresh requests are zeroed first by ``reset_recurrent_state_rows``), then the
  gated output norm ``rms_norm_gated_token_major``;
* plain decode rows (one per request): ``kda_decode``, the conv, recurrence and gated output
  norm in one launch, the conv window and state row updated in place;
* MTP verify rows (``1 + num_spec`` per request): ``kda_mtp_decode``, which replays the previous
  round's accepted drafts, runs the new rows, commits the state and the conv window after the
  golden (first) row and caches the new drafts for the next round. A generation-only verify step of
  at most ``_GATED_VERIFY_MAX_REQUESTS`` requests on the one-GEMM projection runs
  ``kda_mtp_decode_gated`` instead, which also computes the ``f_b`` / ``g_b`` gate logits (the same
  bits as the batched GEMM) in its launch.

Cache contract (``kv_cache_manager.mamba_layer_cache(layer)``): ``conv`` is the live
``[slots, 3D, 3]`` BF16 conv pool (``[q | k | v]`` sections), ``temporal`` the
``[slots, H, 128, 128]`` V-first recurrent pool (FP32: the GLM cache manager allocates no other). With speculative
decoding the layer cache also carries the verify kernel's replay caches: their committed conv
window is seeded from the live pool (``commit_conv_window``) after every prefill and plain
decode, and ``prev_num_accepted_tokens`` (the previous round's accepted drafts per replay slot,
which the runtime records after sampling) tells the verify kernel how many cached drafts to
replay. The replay caches and the accepted counts are indexed by the requests' replay slots
(``mamba_metadata.replay_state_indices``), which are the state slots unless the cache manager
keeps the replay caches in a pool of their own.

In a breakable prefill CUDA graph (steps with context rows) a layer's core is split around one
graph break: inside the graph, ``graph_prologue`` zeroes the fresh requests' state rows and
``graph_epilogue`` writes the context rows' gated output norm, zeroes the padding rows and seeds
the replay conv windows, all reading the step's counts and slots on the device (``KdaGraphState``);
in the break, ``mixed_core`` runs the prefill convolution and recurrence of the context rows and
the generation rows' decode or verify, on launch plans and scratch the step's layers share
(``KdaMixedStep``, made once per step). Together they compute ``recurrent_core``'s rows and cache
writes.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

<<<<<<< HEAD
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAReplayLayerCache, KDAVerifyMode
=======
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._utils import prefer_pinned
>>>>>>> 3c671e4c5d ([None][perf] Shrink the KDA graph breaks of GLM-5.3-Flash FP8 steps with context rows)

from ..checkpoint import Checkpoint, Cut, cols, rows, share
from ..dims import Dims
from ..ops.gemm.low_m_bf16_gemm import gb300_gemms, low_m_bf16_gemm
from ..ops.norm.rms_norm_gated_token_major import rms_norm_gated_token_major
from ..ops.ssm.kda_decode import kda_decode
from ..ops.ssm.kda_mixed_graph import (
    bounds_values,
    kda_commit_conv_windows,
    kda_mixed_epilogue,
    kda_reset_fresh_rows,
)
from ..ops.ssm.kda_mtp_decode import kda_mtp_decode, kda_mtp_decode_gated
from ..ops.ssm.kda_prefill import kda_prefill, kda_prefill_planned, plan_kda_prefill
from ..ops.ssm.kda_prefill_conv import (
    kda_prefill_conv,
    kda_prefill_conv_planned,
    plan_kda_prefill_conv,
)
from ..ops.ssm.reset_recurrent_state_rows import reset_recurrent_state_rows
from ..schedule import StepSchedule
from .streams import AuxStream

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.metadata import (
        Glm5NextMamba2Metadata,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaLayerCache

#: The head size and conv width the KDA kernels implement.
_HEAD_DIM = 128
_CONV_WIDTH = 4
#: The ``[f_a; g_a; b]`` projection's rows are padded to a multiple of this.
_GATE_ROWS_ALIGN = 8
#: Captured generation steps of at most this many rows run the gate projections on the aux
#: stream beside the ``[q; k; v]`` GEMM.
_OVERLAP_MAX_ROWS = 128
#: Generation steps of at most this many rows on GB300 (``gb300_gemms``) run the layer's input
#: projections as one GEMM.
_FUSED_MAX_ROWS = 128
#: Generation-only verify steps of at most this many requests (on the one-GEMM projection) compute the gates' up
#: projections inside the verify kernel (``kda_mtp_decode_gated``, one CTA per (head, request) and SM).
_GATED_VERIFY_MAX_REQUESTS = 9


@dataclass
class KdaWeights:
    """One KDA layer at this rank's heads (``H`` heads, ``D = H * 128`` channels), in the
    layouts the operations read."""

    #: [3D + 2 * 128 + H padded to 8, hidden] bf16, rows [q; k; v; f_a; g_a; b; zeros]: every input
    #: projection of the layer, one GEMM for generation rows; ``qkv`` and ``fa_ga_b`` are its row views.
    proj: torch.Tensor
    qkv: torch.Tensor  # [3D, hidden] bf16, rows [q; k; v] (a view of proj)
    #: [2 * 128 + H padded to 8, hidden] bf16, rows [f_a; g_a; b; zeros] (a view of proj)
    fa_ga_b: torch.Tensor
    fb_gb: torch.Tensor  # [2D, 128] bf16, rows [f_b; g_b]
    #: ``fb_gb`` as the batched GEMM's ``[2, 128, D]`` operand ``(f_b^T, g_b^T)`` (a view).
    fb_gb_t: torch.Tensor
    o_proj: torch.Tensor  # [hidden, D] bf16, this rank's input columns
    a_log: torch.Tensor  # [H] fp32
    dt_bias: torch.Tensor  # [D] fp32
    o_norm: torch.Tensor  # [128] bf16, the gated output norm's weight
    o_norm_f32: torch.Tensor  # [128] fp32, the same values for the fused decode / verify norms
    conv: torch.Tensor  # [3D, 4] bf16, the q, k and v taps stacked (prefill conv)
    conv_t: tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # q, k, v taps [4, D] bf16 (decode)
    conv_f32: tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # q, k, v taps [D, 4] fp32 (verify)
    conv_bias: torch.Tensor  # [D] bf16 zeros, the decode kernel's bias of the bias-free conv


def load_kda(ck: Checkpoint, dims: Dims, layer: int) -> KdaWeights:
    """Read layer ``layer``'s KDA tensors at this rank's heads and build the operations' layouts.

    Every ``self_attn`` tensor of the layer is read once: rows of this rank's channels for
    ``q / k / v_proj``, ``f_b / g_b_proj``, the conv taps and ``dt_bias``; rows of this rank's
    heads for ``b_proj`` and ``A_log``; this rank's input columns of ``o_proj``; ``f_a / g_a_proj``
    and ``o_norm`` whole. Projections, taps and the norm are BF16, ``A_log`` and ``dt_bias`` FP32.
    """
    assert dims.kda_head_dim == _HEAD_DIM and dims.kda_conv_size == _CONV_WIDTH, (
        f"the KDA kernels take head_dim {_HEAD_DIM} and conv width {_CONV_WIDTH}, not "
        f"{dims.kda_head_dim} and {dims.kda_conv_size}"
    )
    prefix = f"{dims.layer_prefix(layer)}self_attn."
    hidden, hd = dims.hidden, dims.kda_head_dim
    heads, d = dims.kda_heads_local, dims.kda_channels_local
    h0, h1 = share(dims.kda_heads, dims.tp_size, dims.tp_rank)
    channels = rows(h0 * hd, h1 * hd)
    device = ck.device
    bf16 = torch.bfloat16

    def read(name: str, cut: Optional[Cut] = None, dtype: torch.dtype = bf16) -> torch.Tensor:
        return ck.read(f"{prefix}{name}", cut=cut, dtype=dtype)

    num_gate_rows = 2 * hd + heads
    gate_rows = -(-num_gate_rows // _GATE_ROWS_ALIGN) * _GATE_ROWS_ALIGN
    proj = torch.zeros((3 * d + gate_rows, hidden), dtype=bf16, device=device)
    qkv, fa_ga_b = proj[: 3 * d], proj[3 * d :]
    conv = torch.empty((3 * d, _CONV_WIDTH), dtype=bf16, device=device)
    for i, part in enumerate("qkv"):
        qkv[i * d : (i + 1) * d] = read(f"{part}_proj.weight", channels)
        taps = read(f"{part}_conv1d.weight", channels)
        assert taps.shape == (d, 1, _CONV_WIDTH), f"{prefix}{part}_conv1d: {tuple(taps.shape)}"
        conv[i * d : (i + 1) * d] = taps.squeeze(1)
    fa_ga_b[:hd] = read("f_a_proj.weight")
    fa_ga_b[hd : 2 * hd] = read("g_a_proj.weight")
    fa_ga_b[2 * hd : num_gate_rows] = read("b_proj.weight", rows(h0, h1))
    fb_gb = torch.empty((2 * d, hd), dtype=bf16, device=device)
    fb_gb[:d] = read("f_b_proj.weight", channels)
    fb_gb[d:] = read("g_b_proj.weight", channels)
    o_norm = read("o_norm.weight")
    assert o_norm.shape == (hd,), f"{prefix}o_norm: {tuple(o_norm.shape)}"
    weights = KdaWeights(
        proj=proj,
        qkv=qkv,
        fa_ga_b=fa_ga_b,
        fb_gb=fb_gb,
        fb_gb_t=fb_gb.view(2, d, hd).transpose(1, 2),
        o_proj=read("o_proj.weight", cols(h0 * hd, h1 * hd)),
        # Own allocations: the verify kernel takes every operand as 16-byte aligned unchecked, and
        # a read may be a view into the entry it was cut from.
        a_log=read("A_log", rows(h0, h1), torch.float32).clone(),
        dt_bias=read("dt_bias", channels, torch.float32).clone(),
        o_norm=o_norm,
        o_norm_f32=o_norm.float(),
        conv=conv,
        conv_t=tuple(t.t().contiguous() for t in conv.split(d)),
        conv_f32=tuple(t.float().contiguous() for t in conv.split(d)),
        conv_bias=torch.zeros(d, dtype=bf16, device=device),
    )
    assert weights.o_proj.shape == (hidden, d), f"{prefix}o_proj: {tuple(weights.o_proj.shape)}"
    assert weights.a_log.shape == (heads,) and weights.dt_bias.shape == (d,), (
        f"{prefix}A_log {tuple(weights.a_log.shape)}, dt_bias {tuple(weights.dt_bias.shape)}"
    )
    return weights


def _commit_conv_window(
    cache: MambaLayerCache,
    slots: torch.Tensor,
    replay_slots: torch.Tensor,
    conv_pool: torch.Tensor,
) -> None:
    """Seed the verify kernel's replay conv caches from the live conv pool, which a prefill or a
    plain decode just advanced: row ``slots[n]`` of the pool goes to replay row
    ``replay_slots[n]`` (a layer cache without replay caches has none)."""
    if (
        isinstance(cache, KDAReplayLayerCache)
        and cache.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY
    ):
        cache.commit_conv_window(slots, conv_pool, replay_slots)


class KdaProjections(NamedTuple):
    qkv: torch.Tensor
    beta: torch.Tensor
    forget: torch.Tensor
    out_gate: torch.Tensor

    def rows(self, start: int, end: int) -> KdaProjections:
        return KdaProjections(
            self.qkv[start:end],
            self.beta[start:end],
            self.forget[start:end],
            self.out_gate[start:end],
        )


class KdaLayerCaches:
    """Each KDA layer's cache view (``kv_cache_manager.mamba_layer_cache``), kept across steps.

    The views address one manager's pools: a call with another manager (the engine replaces the one it sized
    the cache with) drops them, and ``refresh`` also drops them when the first KDA layer's pools moved.
    """

    def __init__(self) -> None:
        self._manager: Optional[weakref.ref] = None
        self._probe: Optional[tuple[int, int]] = None
        self._caches: dict[int, MambaLayerCache] = {}

    def _bind(self, manager) -> None:
        if self._manager is None or self._manager() is not manager:
            self._caches = {}
            self._manager = weakref.ref(manager)
            self._probe = None

    def refresh(self, manager, first_layer: int) -> None:
        """Drop the kept views unless they still address ``manager``'s pools."""
        self._bind(manager)
        current = manager.mamba_layer_cache(first_layer)
        probe = (current.temporal.data_ptr(), current.conv.data_ptr())
        if self._probe != probe:
            self._caches = {first_layer: current}
            self._probe = probe

    def get(self, manager, layer_idx: int) -> MambaLayerCache:
        self._bind(manager)
        cache = self._caches.get(layer_idx)
        if cache is None:
            cache = self._caches[layer_idx] = manager.mamba_layer_cache(layer_idx)
        return cache


class _GraphSite(device_copy.CopySiteEnum):
    BOUNDS = ("glm53_fp8.kda_graph_bounds", device_copy.Direction.H2D)
    SLOTS = ("glm53_fp8.kda_graph_slots", device_copy.Direction.D2D)


class KdaGraphState:
    """What the in-graph parts of the KDA layers read in a breakable-graph step: the step's counts
    (``bounds``: context rows, live rows, context requests) and the context requests' slots, replay
    slots and fresh flags, in buffers of the target's own that keep their addresses for the graphs'
    life. ``prepare`` refreshes them before every forward or replay of a step.

    Args:
        max_batch: the requests a step can hold (the hybrid metadata's slot buffer length).
        device: the buffers' device.
    """

    def __init__(self, max_batch: int, device: torch.device) -> None:
        self.bounds = torch.zeros(4, dtype=torch.int32, device=device)
        self.slots = torch.zeros(max_batch, dtype=torch.int32, device=device)
        self.replay_slots = torch.zeros(max_batch, dtype=torch.int32, device=device)
        self.has_init = torch.ones(max_batch, dtype=torch.bool, device=device)

    def prepare(self, step: StepSchedule) -> None:
        hybrid = step.metadata.mamba_metadata
        num_contexts = step.num_contexts
        assert num_contexts <= self.slots.shape[0], (
            f"{num_contexts} context requests exceed the {self.slots.shape[0]} slots the graphs read"
        )
        counts = bounds_values(
            step.num_ctx_tokens,
            step.num_ctx_tokens + step.num_generation_tokens,
            num_contexts,
        )
        host = torch.tensor(counts, dtype=torch.int32, pin_memory=prefer_pinned())
        device_copy.copy(_GraphSite.BOUNDS, self.bounds, host)
        device_copy.copy(
            _GraphSite.SLOTS, self.slots[:num_contexts], hybrid.state_indices[:num_contexts]
        )
        device_copy.copy(
            _GraphSite.SLOTS,
            self.replay_slots[:num_contexts],
            hybrid.replay_state_indices[:num_contexts],
        )
        device_copy.copy(
            _GraphSite.SLOTS, self.has_init[:num_contexts], hybrid.has_initial_states[:num_contexts]
        )


class KdaMixedStep:
    """What the KDA layers of one step with context rows share in their ``mixed_core``: made once, by the first
    layer, and read by every layer of the step.

    It holds the context and generation slots the layers' kernels take, the launch plans of the prefill
    convolution and recurrence (``plan_kda_prefill_conv``, ``plan_kda_prefill``), the layer caches, and scratch
    for the convolution's outputs. The layers run one after another on one stream, so a layer's kernels have
    read the scratch before the next layer's write it.

    Args:
        step: the step's schedule.
        layer: the step's first KDA layer.
        beta: its ``[T, H]`` beta logits view (the layout every layer's view shares).
        caches: the layer caches the target keeps across steps.
    """

    def __init__(
        self, step: StepSchedule, layer: KdaLayer, beta: torch.Tensor, caches: KdaLayerCaches
    ) -> None:
        hybrid = step.metadata.mamba_metadata
        manager = step.metadata.kv_cache_manager
        caches.refresh(manager, layer.layer_idx)
        self.manager = manager
        self.caches = caches
        num_contexts = step.num_contexts
        batch = num_contexts + step.num_generations
        c = step.num_ctx_tokens
        self.num_ctx_tokens = c
        self.num_rows = c + step.num_generation_tokens
        self.num_generations = step.num_generations
        self.tokens_per_request = step.gen_tokens_per_request
        slots = hybrid.state_indices[:batch]
        replay_slots = hybrid.replay_state_indices[:batch]
        self.slots = slots[:num_contexts]
        has_init = hybrid.has_initial_states[:num_contexts]
        self.generation_slots = hybrid.generation_state_indices
        if self.generation_slots is None:
            self.generation_slots = slots[num_contexts:]
        self.generation_replay_slots = hybrid.generation_replay_state_indices
        if self.generation_replay_slots is None:
            self.generation_replay_slots = replay_slots[num_contexts:]
        heads, hd = layer.heads, layer.head_dim
        state_dtype = caches.get(manager, layer.layer_idx).temporal.dtype
        self.conv = plan_kda_prefill_conv(
            tokens=c,
            heads=heads,
            starts=hybrid.query_start_loc[: num_contexts + 1],
            slots=self.slots,
            has_init=has_init,
            max_seqlen=hybrid.kda_max_seqlen,
        )
        self.prefill = plan_kda_prefill(
            tokens=c,
            heads=heads,
            state_dtype=state_dtype,
            cu_seqlens=hybrid.query_start_loc_long[: num_contexts + 1],
            state_indices=self.slots,
            seq_order=hybrid.kda_seq_order,
            cu_chunks=hybrid.kda_cu_chunks,
            scale=layer.scale,
            lower_bound=layer.lower_bound,
            beta_row_stride=beta.stride(0),
        )
        # Scratch for the convolution's q, k and v, [1, c, H, 128] each.
        self.q, self.k, self.v = beta.new_empty((3, 1, c, heads, hd)).unbind(0)

    def cache(self, layer_idx: int) -> MambaLayerCache:
        return self.caches.get(self.manager, layer_idx)


class KdaLayer:
    """One KDA layer's forward: the unreduced ``o_proj`` partial of every row of a step.

    Args:
        w: the layer's weights (``load_kda``).
        dims: the model's sizes and this rank's shares.
        layer_idx: the decoder layer's index, which names its recurrent and conv state in the
            hybrid cache.
        aux: the aux stream the gate projections of a captured generation step run on.
    """

    def __init__(self, w: KdaWeights, dims: Dims, layer_idx: int, aux: AuxStream) -> None:
        self.w = w
        self.layer_idx = layer_idx
        self.heads = dims.kda_heads_local
        self.head_dim = dims.kda_head_dim
        self.channels = dims.kda_channels_local
        self.lower_bound = dims.kda_gate_lower_bound
        self.scale = dims.kda_head_dim**-0.5
        self.norm_eps = dims.rms_eps
        self.aux = aux

    def partial(
        self, x: torch.Tensor, step: StepSchedule, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        """This rank's ``o_proj`` partial (before the TP reduction) of every row of the step.

        Args:
            x: ``[N, hidden]`` bf16, the step's rows packed context first (``N`` is
                ``step.num_ctx_tokens + step.num_generation_tokens``).
            step: the step's schedule.
            attn_metadata: the engine-prepared metadata: its ``mamba_metadata`` (slots, packed
                context offsets, prefill schedules) and ``kv_cache_manager``.

        Returns:
            ``[N, hidden]`` bf16.
        """
        n = step.num_ctx_tokens
        assert x.shape[0] == n + step.num_generation_tokens
        if (
            n == 0
            and step.gen_tokens_per_request > 1
            and step.num_generations <= _GATED_VERIFY_MAX_REQUESTS
            and x.shape[0] <= _FUSED_MAX_ROWS
            and gb300_gemms()
        ):
            return low_m_bf16_gemm(self._verify_gated(x, step, attn_metadata), self.w.o_proj)
        context = self.project(x[:n]) if n else None
        generation = self.project(x[n:], generation=True) if step.num_generations else None
        core = self.recurrent_core(step, attn_metadata, context, generation)
        return low_m_bf16_gemm(core, self.w.o_proj)

    def recurrent_core(
        self,
        step: StepSchedule,
        attn_metadata: AttentionMetadata,
        context: Optional[KdaProjections],
        generation: Optional[KdaProjections],
    ) -> torch.Tensor:
        """Update only live slots, consuming the projections in packed step order."""
        num_contexts = step.num_contexts
        hybrid = attn_metadata.mamba_metadata
        cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        batch = num_contexts + step.num_generations
        slots = hybrid.state_indices[:batch]
        replay_slots = hybrid.replay_state_indices[:batch]
        cores = []
        if context is not None:
            cores.append(
                self._prefill(
                    context,
                    hybrid,
                    cache,
                    slots[:num_contexts],
                    replay_slots[:num_contexts],
                )
            )
        if generation is not None:
            # A 16-byte-aligned copy when the verify kernel needs one, else the slots' tail.
            generation_slots = hybrid.generation_state_indices
            if generation_slots is None:
                generation_slots = slots[num_contexts:]
            generation_replay_slots = hybrid.generation_replay_state_indices
            if generation_replay_slots is None:
                generation_replay_slots = replay_slots[num_contexts:]
            tokens = step.gen_tokens_per_request
            if tokens == 1:
                cores.append(
                    self._decode(generation, cache, generation_slots, generation_replay_slots)
                )
            else:
                cores.append(
                    self._verify(
                        generation, tokens, cache, generation_slots, generation_replay_slots
                    )
                )
        return cores[0] if len(cores) == 1 else torch.cat(cores)

    def _verify_gated(
        self, x: torch.Tensor, step: StepSchedule, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        """The gated core ``[N, D]`` of a generation-only verify step's rows ``x``: one GEMM over ``proj``, then
        the verify with the gates' up projections in its launch (``kda_mtp_decode_gated``); what
        ``recurrent_core(step, attn_metadata, None, self.project(x, generation=True))`` returns."""
        hybrid = attn_metadata.mamba_metadata
        cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        if not getattr(cache, "has_kda_replay_caches", False):
            raise RuntimeError(
                f"KDA layer {self.layer_idx}: a verify step needs the KDA replay caches, which the "
                "cache manager allocates for speculative decoding the fused verify kernel supports"
            )
        batch = step.num_generations
        slots = hybrid.generation_state_indices
        if slots is None:
            slots = hybrid.state_indices[:batch]
        replay_slots = hybrid.generation_replay_state_indices
        if replay_slots is None:
            replay_slots = hybrid.replay_state_indices[:batch]
        w = self.w
        d, hd = self.channels, self.head_dim
        projected = low_m_bf16_gemm(x, w.proj)
        gates = projected[:, 3 * d :]
        out = kda_mtp_decode_gated(
            x_q=self._heads(projected[:, :d]),
            x_k=self._heads(projected[:, d : 2 * d]),
            x_v=self._heads(projected[:, 2 * d : 3 * d]),
            w_q=w.conv_f32[0],
            w_k=w.conv_f32[1],
            w_v=w.conv_f32[2],
            cs_q=cache.kda_conv_q,
            cs_k=cache.kda_conv_k,
            cs_v=cache.kda_conv_v,
            gate_in=gates[:, : 2 * hd],
            beta=gates[:, 2 * hd : 2 * hd + self.heads].unsqueeze(0),
            A_log=w.a_log,
            dt_bias=w.dt_bias,
            recurrent_state=cache.temporal,
            k_cache=cache.kda_k_cache,
            g_cache=cache.kda_g_cache,
            v_cache=cache.kda_v_cache,
            beta_cache=cache.kda_beta_cache,
            ssm_state_indices=slots,
            num_accepted_tokens=cache.prev_num_accepted_tokens,
            num_spec=step.gen_tokens_per_request - 1,
            lower_bound=self.lower_bound,
            scale=self.scale,
            f_b=w.fb_gb[:d],
            g_b=w.fb_gb[d:],
            onorm_weight=w.o_norm_f32,
            onorm_eps=self.norm_eps,
            replay_state_indices=replay_slots,
        )
        return out.view(x.shape[0], d)

    def graph_prologue(self, state: KdaGraphState, cache: MambaLayerCache) -> None:
        """Inside the graph, before the break: zero the state rows of the step's fresh context requests
        (the recurrence reads every slot as its initial state)."""
        kda_reset_fresh_rows(cache.temporal, state.slots, state.has_init, state.bounds)

    def mixed_core(
        self,
        plan: KdaMixedStep,
        qkv: torch.Tensor,
        beta: torch.Tensor,
        forget: torch.Tensor,
        gate: torch.Tensor,
        raw: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """In the break: the prefill convolution and recurrence of the step's context rows into rows
        ``[0, c)`` of ``raw``, and the generation rows' decode or verify (output norm fused) into rows
        ``[c, n)`` of ``out`` (``c = plan.num_ctx_tokens``, ``n = plan.num_rows``), with
        ``recurrent_core``'s kernels and arguments on the step's ``plan``.

        Args:
            plan: the step's ``KdaMixedStep``.
            qkv, beta, forget, gate: ``[T, ...]`` projections of the step's packed rows and their padding
                (``KdaProjections``'s fields), ``T >= n``.
            raw: ``[T, D]`` bf16, contiguous: the context rows' raw recurrence output.
            out: ``[T, D]`` bf16, contiguous: the gated core.
        """
        c, n = plan.num_ctx_tokens, plan.num_rows
        w = self.w
        hd = self.head_dim
        cache = plan.cache(self.layer_idx)
        conv_pool, state_pool = cache.conv, cache.temporal
        q, k, v = plan.q, plan.k, plan.v
        kda_prefill_conv_planned(plan.conv, qkv[:c], w.conv, conv_pool, q, k, v)
        kda_prefill_planned(
            plan.prefill,
            q,
            k,
            v,
            self._heads(forget[:c]),
            beta[:c].unsqueeze(0),
            state_pool,
            w.a_log,
            w.dt_bias.view(self.heads, hd),
            raw[:c].view(1, c, self.heads, hd),
        )
        if plan.num_generations:
            generation = KdaProjections(qkv[c:n], beta[c:n], forget[c:n], gate[c:n])
            slots, replay_slots = plan.generation_slots, plan.generation_replay_slots
            tokens = plan.tokens_per_request
            if tokens == 1:
                self._decode(generation, cache, slots, replay_slots, out=out[c:n])
            else:
                self._verify(generation, tokens, cache, slots, replay_slots, out=out[c:n])

    def graph_epilogue(
        self,
        state: KdaGraphState,
        cache: MambaLayerCache,
        raw: torch.Tensor,
        gate: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Inside the graph, after the break: the context rows' gated output norm into ``out``, zero
        padding rows, and the context requests' conv windows into the verify replay caches."""
        tokens = out.shape[0]
        kda_mixed_epilogue(
            raw.view(-1, self.head_dim),
            gate.view(tokens, self.heads, self.head_dim),
            self.w.o_norm,
            self.norm_eps,
            state.bounds,
            out.view(-1, self.head_dim),
        )
        if getattr(cache, "has_kda_replay_caches", False):
            kda_commit_conv_windows(
                cache.conv,
                cache.kda_conv_q,
                cache.kda_conv_k,
                cache.kda_conv_v,
                state.slots,
                state.replay_slots,
                state.bounds,
            )

    # -- projections ----------------------------------------------------------------------

    def _heads(self, columns: torch.Tensor) -> torch.Tensor:
        """``[n, D]`` columns as the kernels' ``[1, n, H, 128]`` view (the row stride kept)."""
        return columns.unflatten(-1, (self.heads, self.head_dim)).unsqueeze(0)

    def _gate_logits(
        self, fa_ga_b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(beta [n, H], forget [n, D], out_gate [n, D])`` from the ``[f_a; g_a; b]`` product
        ``fa_ga_b [n, >= 2 * 128 + H]``: ``f_b`` / ``g_b`` as one batched GEMM over its adjacent
        ``f_a`` / ``g_a`` columns. ``beta`` is a column view of ``fa_ga_b``."""
        hd = self.head_dim
        beta = fa_ga_b[:, 2 * hd : 2 * hd + self.heads]
        pair = fa_ga_b[:, : 2 * hd].reshape(-1, 2, hd).transpose(0, 1)  # [2, n, hd] strided
        gates = torch.bmm(pair, self.w.fb_gb_t)  # [2, n, D]
        return beta, gates[0], gates[1]

    def _gates(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The gate logits of rows ``x [n, hidden]``: the ``[f_a; g_a; b]`` GEMM, then
        ``_gate_logits``."""
        return self._gate_logits(low_m_bf16_gemm(x, self.w.fa_ga_b))

    def project(self, x: torch.Tensor, generation: bool = False) -> KdaProjections:
        """``(qkv [n, 3D], (beta, forget, out_gate))`` of rows ``x``. Generation rows of at most
        ``_FUSED_MAX_ROWS`` on GB300 (``gb300_gemms``) run every input projection as one GEMM
        over ``proj`` (``qkv`` and the gate logits' input are column views of its output). Otherwise,
        in a captured step of at most ``_OVERLAP_MAX_ROWS`` rows the gate projections run on the aux
        stream while the ``[q; k; v]`` GEMM runs on the current one, and both run in order beyond."""
        if generation and x.shape[0] <= _FUSED_MAX_ROWS and gb300_gemms():
            projected = low_m_bf16_gemm(x, self.w.proj)
            qkv_cols = 3 * self.channels
            return KdaProjections(
                projected[:, :qkv_cols], *self._gate_logits(projected[:, qkv_cols:])
            )
        qkv = lambda: low_m_bf16_gemm(x, self.w.qkv)  # noqa: E731
        gates = lambda: self._gates(x)  # noqa: E731
        if x.shape[0] > _OVERLAP_MAX_ROWS:
            return KdaProjections(qkv(), *gates())
        projected, controls = self.aux.fork_join(qkv, gates)
        return KdaProjections(projected, *controls)

    # -- the three row kinds ----------------------------------------------------------------

    def _prefill(
        self,
        inputs: KdaProjections,
        hybrid: Glm5NextMamba2Metadata,
        cache: MambaLayerCache,
        slots: torch.Tensor,
        replay_slots: torch.Tensor,
    ) -> torch.Tensor:
        """The gated core ``[T, D]`` of the context rows of ``slots`` (int32
        ``[num_contexts]``), each sequence continuing from its slot's conv history and state;
        ``replay_slots`` are the same requests' replay-cache slots."""
        w = self.w
        qkv, beta, forget, out_gate = inputs
        tokens, num_contexts = qkv.shape[0], slots.shape[0]
        conv_pool, state_pool = cache.conv, cache.temporal
        has_init = hybrid.has_initial_states[:num_contexts]
        # The recurrence reads every slot as its initial state, so fresh slots start from zero;
        # the prefill conv clears fresh conv histories itself.
        reset_recurrent_state_rows(
            recurrent_states=state_pool, state_indices=slots, has_initial_states=has_init
        )
        q, k, v = kda_prefill_conv(
            src=qkv,
            weight=w.conv,
            conv_state=conv_pool,
            starts=hybrid.query_start_loc[: num_contexts + 1],
            slots=slots,
            has_init=has_init,
            max_seqlen=hybrid.kda_max_seqlen,
        )
        o = kda_prefill(
            q=q,
            k=k,
            v=v,
            g=self._heads(forget),
            beta=beta.unsqueeze(0),
            state_pool=state_pool,
            state_indices=slots,
            cu_seqlens=hybrid.query_start_loc_long[: num_contexts + 1],
            A_log=w.a_log,
            dt_bias=w.dt_bias,
            scale=self.scale,
            lower_bound=self.lower_bound,
            mode="auto",
            max_seqlen=hybrid.kda_max_seqlen,
            seq_order=hybrid.kda_seq_order,
            cu_chunks=hybrid.kda_cu_chunks,
            sm_reserve=0,  # feeds the Small-BH route only
        )
        _commit_conv_window(cache, slots, replay_slots, conv_pool)
        core = rms_norm_gated_token_major(
            o.view(-1, self.head_dim),
            out_gate.view(tokens, self.heads, self.head_dim),
            w.o_norm,
            self.norm_eps,
            gate_activation="sigmoid",
        )
        return core.view(tokens, self.channels)

    def _decode(
        self,
        inputs: KdaProjections,
        cache: MambaLayerCache,
        slots: torch.Tensor,
        replay_slots: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The gated core ``[B, D]`` of one new row per request (``slots``
        int32 ``[B]``); the requests' conv windows and FP32 state rows advance in place, and
        their replay-cache rows ``replay_slots`` take the new conv windows. Written to ``out``
        (contiguous ``[B, D]``) when given."""
        w = self.w
        d, batch = self.channels, inputs.qkv.shape[0]
        conv_pool, state_pool = cache.conv, cache.temporal
        assert state_pool.dtype == torch.float32, f"KDA state pool {state_pool.dtype}, not FP32"
        qkv, beta, forget, out_gate = inputs
        if out is None:
            # Allocated per call: inside a CUDA graph capture this is the graph pool's stable buffer.
            out = qkv.new_empty((batch, 1, self.heads, self.head_dim))
        else:
            out = out.view(batch, 1, self.heads, self.head_dim)
        kda_decode(
            x_q=self._heads(qkv[:, :d]),
            x_k=self._heads(qkv[:, d : 2 * d]),
            x_v=self._heads(qkv[:, 2 * d : 3 * d]),
            w_q_t=w.conv_t[0],
            w_k_t=w.conv_t[1],
            w_v_t=w.conv_t[2],
            bias_q=w.conv_bias,
            bias_k=w.conv_bias,
            bias_v=w.conv_bias,
            conv_state_q=conv_pool[:, :d],
            conv_state_k=conv_pool[:, d : 2 * d],
            conv_state_v=conv_pool[:, 2 * d :],
            a_log=w.a_log,
            g=self._heads(forget),
            dt_bias=w.dt_bias,
            beta=beta.unsqueeze(0),
            onorm_g=self._heads(out_gate),
            onorm_weight=w.o_norm_f32,
            ssm_state_indices=slots,
            state=state_pool,
            lower_bound=self.lower_bound,
            scale=self.scale,
            onorm_eps=self.norm_eps,
            output=out,
        )
        _commit_conv_window(cache, slots, replay_slots, conv_pool)
        return out.view(batch, d)

    def _verify(
        self,
        inputs: KdaProjections,
        tokens_per_request: int,
        cache: MambaLayerCache,
        slots: torch.Tensor,
        replay_slots: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The gated core ``[B * T, D]`` of ``T = tokens_per_request`` rows per request (the
        golden row, then ``T - 1`` drafts; ``slots`` and their replay-cache
<<<<<<< HEAD
        slots ``replay_slots`` int32 ``[B]``)."""
        if (
            not isinstance(cache, KDAReplayLayerCache)
            or cache.kda_verify_mode is not KDAVerifyMode.FUSED_REPLAY
        ):
=======
        slots ``replay_slots`` int32 ``[B]``). Written to ``out`` (contiguous ``[B * T, D]``) when
        given."""
        if not getattr(cache, "has_kda_replay_caches", False):
>>>>>>> 3c671e4c5d ([None][perf] Shrink the KDA graph breaks of GLM-5.3-Flash FP8 steps with context rows)
            raise RuntimeError(
                f"KDA layer {self.layer_idx}: a verify step needs the KDA replay caches, which the "
                "cache manager allocates for speculative decoding the fused verify kernel supports"
            )
        w = self.w
        d = self.channels
        qkv, beta, forget, out_gate = inputs
        out = kda_mtp_decode(
            x_q=self._heads(qkv[:, :d]),
            x_k=self._heads(qkv[:, d : 2 * d]),
            x_v=self._heads(qkv[:, 2 * d : 3 * d]),
            w_q=w.conv_f32[0],
            w_k=w.conv_f32[1],
            w_v=w.conv_f32[2],
            cs_q=cache.kda_conv_q,
            cs_k=cache.kda_conv_k,
            cs_v=cache.kda_conv_v,
            g=self._heads(forget),
            beta=beta.unsqueeze(0),
            A_log=w.a_log,
            dt_bias=w.dt_bias,
            recurrent_state=cache.temporal,
            k_cache=cache.kda_k_cache,
            g_cache=cache.kda_g_cache,
            v_cache=cache.kda_v_cache,
            beta_cache=cache.kda_beta_cache,
            ssm_state_indices=slots,
            num_accepted_tokens=cache.prev_num_accepted_tokens,
            num_spec=tokens_per_request - 1,
            lower_bound=self.lower_bound,
            scale=self.scale,
            onorm_g=self._heads(out_gate),
            onorm_weight=w.o_norm_f32,
            onorm_eps=self.norm_eps,
            replay_state_indices=replay_slots,
            out=None if out is None else out.view(1, qkv.shape[0], self.heads, self.head_dim),
        )
        return out.view(qkv.shape[0], d)
