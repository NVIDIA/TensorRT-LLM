# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KV cache manager's pools as this target sees them, and their contract.

The engine builds the stock ``Qwen4ExpHybridCacheManager`` (``modules/qwen4_exp/cache_manager.py``,
a ``MambaHybridCacheManagerV2``): ``Qwen4ExpForConditionalGeneration`` prefers KV cache manager V2,
and QSA, this architecture's default sparse attention, requires it. The manager is sized from the
text config (the composite model hands its ``text_config`` on), and `pool_geometry` derives the
same shapes from it. This target runs on one rank, so every pool holds every head:

===================  =====================================================  ==================
pool                 shape after the slot dim                               this checkpoint
===================  =====================================================  ==================
paged K/V (HND)      ``[2, H_kv, tokens_per_block, head_dim]`` bf16         ``[2, 2, 32, 256]``
QSA index plane      ``[tokens_per_block, index_kv_heads, index_dim]`` bf16 ``[32, 1, 128]``
QSA position plane   ``[tokens_per_block, 3]`` int32                        ``[32, 3]``
GDN conv state       ``[2 * H_k * D_k + H_v * D_v, kernel - 1]`` bf16       ``[8192, 3]``
GDN recurrent state  ``[H_v, D_v, D_k]`` bf16                               ``[32, 128, 128]``
PLE conv state       ``[hc_count * hidden, (ple_kernel - 1) * n]`` bf16     ``[8192, 9]``
PLE n-gram history   ``[n - 1]`` int64                                      ``[2]``
===================  =====================================================  ==================

``H_kv`` is ``num_key_value_heads``; ``H_k``/``D_k`` and ``H_v``/``D_v`` are the GDN key and value
heads (``linear_num_key_heads``, ``linear_key_head_dim``, ...); ``kernel`` is
``linear_conv_kernel_dim``, ``ple_kernel`` ``ple_conv_kernel_size`` and ``n`` ``ngram_size``. The
page size is the runtime's ``kv_cache_config.tokens_per_block`` (32 by default). The conv channels
are ``[q | k | v]`` (the manager's ``conv_state_layout`` "q_k_v"). Each attention layer has its own
QSA index plane; the position plane is request-wide, one for all of them. The PLE pools belong to
the GDN slot of the PLE layer (``ple_layer_ids`` counts from one: layer 1 here). With a BF16 K/V
pool no QSA page can be the size of a K/V page, so the manager registers both planes as roles of
their own and never packs them into one ``QSA_SIDE_PLANES`` page.

The recurrent state is bf16, though the checkpoint's ``mamba_ssm_dtype`` is float32. The manager
takes its dtype from ``quant_config.mamba_ssm_cache_dtype``, which the loader sets from
``kv_cache_config.mamba_ssm_cache_dtype`` (``validate_and_set_mamba_ssm_cache_dtype``). Its default,
``auto``, which the gates keep, resolves (``resolve_auto_ssm_cache_dtype``) to an explicit
``mamba_ssm_cache_dtype`` field of the config, else to the model dtype: bf16 here.
``mamba_ssm_dtype`` is the SSM compute dtype and is deliberately not read
(``resolve_ssm_cache_dtype``). The built-in implementation ran with this bf16 state, and both
references were measured with it. Setting ``mamba_ssm_cache_dtype: float32`` would give an fp32
pool, which this target does not serve (`SSM_STATE_DTYPES`).

With one-model MTP the draft layer (global layer ``num_hidden_layers``) gets a draft manager of its
own (``should_use_separate_draft_kv_cache``): paged K/V and the QSA planes at the trunk's shapes,
and no recurrent or PLE state. The trunk's manager adds the GDN verify buffers. This target's model
holds no ``Qwen3NextGatedDeltaNet``, so the manager takes neither the GDN MTP replay nor the fused
verify (``uses_gdn_mtp_replay``, ``uses_gdn_fused_verify``). With ``TRTLLM_USE_GDN_REPLAY`` at its
default it runs the cached replay (``GDNReplayState``): per-step conv windows, and per GDN layer a
double-buffered history over replay slots of its own, ``max_draft_len + 1`` rows a step.

The ``check_*`` functions read only ``.shape``, ``.dtype`` and ``.stride()``, so they run on meta
tensors as well as on a manager's views. Each rejects a pool its consuming kernel would accept and
mis-address.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

#: Coordinates per token in the QSA position plane (the mRoPE layout's three rows).
QSA_POSITION_AXES = 3

#: The recurrent-state pool dtypes this target serves: the bf16 the manager allocates under
#: `kv_cache_config.mamba_ssm_cache_dtype: auto`, which the references were measured with.
SSM_STATE_DTYPES = (torch.bfloat16,)

#: The cached replay's history length: the manager's `MIN_REPLAY_HISTORY_SIZE`, which it keeps
#: while a step carries no more rows.
GDN_REPLAY_HISTORY = 16

#: Most query rows per generation request in a verify step: the cached replay serves at most 8
#: tokens a step (`_gdn_replay_gate`).
MAX_VERIFY_WIDTH = 8

#: State slots past one per request: the CUDA-graph padding dummy's (one draft length, no
#: attention DP; `_get_num_cuda_graph_padding_dummy_slots`).
CUDA_GRAPH_PADDING_DUMMY_SLOTS = 1


class PoolGeometry(NamedTuple):
    """The pool shapes this target binds; one rank holds every head."""

    tokens_per_block: int
    heads_kv: int  # KV heads in a K/V page
    head_dim: int
    index_kv_heads: int
    index_head_dim: int
    conv_dim: int  # GDN conv channels, [q | k | v]
    conv_kernel: int
    num_k_heads: int  # GDN key heads
    num_v_heads: int  # GDN value heads
    head_k_dim: int
    head_v_dim: int
    stream: int  # the hyper-connection stream width: the PLE conv channels
    ple_state_len: int
    ngram_context_len: int
    dtype: torch.dtype  # the activation dtype: K/V, QSA index, GDN conv and PLE conv pools

    @property
    def conv_sections(self) -> tuple[int, int, int]:
        """The q, k and v channel widths of the conv state, in that order."""
        key = self.num_k_heads * self.head_k_dim
        return key, key, self.num_v_heads * self.head_v_dim


class PoolLayers(NamedTuple):
    """Which decoder layers own which pools."""

    attention: tuple[int, ...]  # full-attention layers: paged K/V and a QSA index plane each
    gdn: tuple[int, ...]  # Gated-DeltaNet layers: conv and recurrent state
    ple: int  # the PLE layer (zero-based), a GDN layer whose slot also holds the PLE state
    draft: int  # the MTP draft layer's global index, past the trunk


def pool_geometry(cfg, *, tokens_per_block: int, dtype: torch.dtype) -> PoolGeometry:
    """The pools this target binds.

    Args:
        cfg: the engine-normalized text config (`Qwen4ExpTextConfig`) the manager is sized from.
        tokens_per_block: the manager's page size (`kv_cache_config.tokens_per_block`).
        dtype: the activation dtype, which the K/V pool also stores (no KV-cache quantization).
    """
    return PoolGeometry(
        tokens_per_block=tokens_per_block,
        heads_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        index_kv_heads=cfg.indexer_kv_heads,
        index_head_dim=cfg.indexer_head_dim,
        conv_dim=2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
        + cfg.linear_num_value_heads * cfg.linear_value_head_dim,
        conv_kernel=cfg.linear_conv_kernel_dim,
        num_k_heads=cfg.linear_num_key_heads,
        num_v_heads=cfg.linear_num_value_heads,
        head_k_dim=cfg.linear_key_head_dim,
        head_v_dim=cfg.linear_value_head_dim,
        stream=cfg.hc_count * cfg.hidden_size,
        ple_state_len=(cfg.ple_conv_kernel_size - 1) * cfg.ngram_size,
        ngram_context_len=cfg.ngram_size - 1,
        dtype=dtype,
    )


def pool_layers(cfg) -> PoolLayers:
    """The layers of each pool, from `layer_types`, the one-based `ple_layer_ids` and the trunk
    depth."""
    kinds = list(cfg.layer_types)
    attention = tuple(i for i, kind in enumerate(kinds) if kind == "full_attention")
    gdn = tuple(i for i, kind in enumerate(kinds) if kind == "linear_attention")
    if len(attention) + len(gdn) != len(kinds) or len(kinds) != cfg.num_hidden_layers:
        raise ValueError(
            f"layer_types {sorted(set(kinds))} over {len(kinds)} of {cfg.num_hidden_layers} "
            "layers; the manager knows full_attention and linear_attention layers"
        )
    ple = [layer_id - 1 for layer_id in (cfg.ple_layer_ids or [])]
    if len(ple) != 1 or ple[0] not in gdn:
        raise ValueError(
            f"ple_layer_ids {cfg.ple_layer_ids}: the manager holds the PLE state in the GDN slot "
            "of exactly one linear-attention layer"
        )
    return PoolLayers(attention, gdn, ple[0], cfg.num_hidden_layers)


# ------------------------------------------------------------------ contract ---


def require(cm, names, what: str) -> None:
    """`cm` exposes every attribute in `names`, which this target reads to `what`."""
    for name in names:
        assert hasattr(cm, name), (
            f"the KV cache manager {type(cm).__name__} does not expose {name}; this target {what}"
        )


def _dense(shape) -> tuple[int, ...]:
    strides, step = [], 1
    for n in reversed(shape):
        strides.append(step)
        step *= n
    return tuple(reversed(strides))


def _check_pool(t, what, lead, tail, dtype) -> None:
    """`t` has `lead` leading dims of any size, then exactly `tail`, at `dtype`; each slot's row
    (the `tail` dims) is dense, and slots lie whole rows apart. The consuming kernels address a row
    by its shape and a slot by `stride(0)`, so they need nothing else and accept nothing less."""
    assert t is not None, f"{what}: the runtime did not allocate it"
    expected = ["*"] * lead + [str(n) for n in tail]
    assert t.dim() == lead + len(tail) and tuple(t.shape[lead:]) == tuple(tail), (
        f"{what} is {tuple(t.shape)}, expected [{', '.join(expected)}]"
    )
    assert t.dtype == dtype, f"{what} is {t.dtype}, expected {dtype}"
    strides, dense = tuple(t.stride()), _dense(tail)
    assert all(n == 1 or s == d for n, s, d in zip(tail, strides[lead:], dense)), (
        f"{what} has strides {strides}; past its leading dim(s) a row must be dense, {dense}"
    )
    row = math.prod(tail) * math.prod(t.shape[1:lead])
    assert strides[0] >= row and strides[0] % math.prod(tail) == 0, (
        f"{what}: slots are {strides[0]} elements apart, not a whole number of its "
        f"{math.prod(tail)}-element rows covering the {row} elements of a slot"
    )


def check_position_plane(g: PoolGeometry, position) -> None:
    """The request-wide QSA position plane: `[slots, tokens_per_block, 3]` int32."""
    shape = (g.tokens_per_block, QSA_POSITION_AXES)
    _check_pool(position, "QSA position plane", 1, shape, torch.int32)


def check_attention_pools(g: PoolGeometry, layer: int, index_cache, pool) -> None:
    """One attention layer's QSA index plane (NHD) and its paged K/V, HND with the K and V role
    planes adjacent in each slot: `[slots, 2, H_kv, tokens_per_block, head_dim]`."""
    index_shape = (g.tokens_per_block, g.index_kv_heads, g.index_head_dim)
    _check_pool(index_cache, f"layer {layer}: QSA index plane", 1, index_shape, g.dtype)
    kv_shape = (g.heads_kv, g.tokens_per_block, g.head_dim)
    _check_pool(pool, f"layer {layer}: paged K/V", 2, kv_shape, g.dtype)
    page = math.prod(kv_shape)
    assert pool.shape[1] == 2 and pool.stride(1) == page, (
        f"layer {layer}: paged K/V is {tuple(pool.shape)} with strides {tuple(pool.stride())}; "
        f"the sparse path reads K and V as two adjacent {page}-element pages of a slot"
    )


def check_recurrent_pools(g: PoolGeometry, conv, ssm) -> None:
    """One GDN layer's conv state and recurrent state (key dim innermost)."""
    _check_pool(conv, "conv state pool", 1, (g.conv_dim, g.conv_kernel - 1), g.dtype)
    assert ssm is not None and ssm.dtype in SSM_STATE_DTYPES, (
        f"the recurrent state pool is {None if ssm is None else ssm.dtype}; this target serves "
        f"{' or '.join(str(d) for d in SSM_STATE_DTYPES)}, what "
        "kv_cache_config.mamba_ssm_cache_dtype 'auto' gives this checkpoint"
    )
    ssm_shape = (g.num_v_heads, g.head_v_dim, g.head_k_dim)
    _check_pool(ssm, "recurrent state pool", 1, ssm_shape, ssm.dtype)
    assert conv.shape[0] == ssm.shape[0], (
        f"the conv state has {conv.shape[0]} slots and the recurrent state {ssm.shape[0]}; one "
        "scheduler slot vector addresses both"
    )


def check_conv_layout(g: PoolGeometry, section_dims) -> None:
    """The manager splits the conv channels as `[q | k | v]`, the order the input projection
    writes them in. Another order (`x_b_c`) has the same total width, so the conv kernel would read
    every section from the wrong place."""
    assert tuple(section_dims) == g.conv_sections, (
        f"the manager lays the conv state out as sections {tuple(section_dims)}; this target "
        f"writes [q | k | v] = {g.conv_sections} (conv_state_layout 'q_k_v')"
    )


def check_ple_pools(g: PoolGeometry, ple_conv, ple_ngram, conv) -> None:
    """The PLE layer's dilated conv state and n-gram id history, in the GDN slot space."""
    _check_pool(ple_conv, "PLE conv state", 1, (g.stream, g.ple_state_len), g.dtype)
    # The id-history entry writes int64 into it; an int32 pool raises.
    _check_pool(ple_ngram, "PLE n-gram context pool", 1, (g.ngram_context_len,), torch.int64)
    assert ple_conv.shape[0] == conv.shape[0] == ple_ngram.shape[0], (
        f"the PLE conv state, the GDN conv state and the n-gram history hold {ple_conv.shape[0]}, "
        f"{conv.shape[0]} and {ple_ngram.shape[0]} slots; one scheduler slot vector addresses all"
    )


def check_state_slots(max_batch_size: int, slots: int) -> None:
    """The recurrent-state pools hold a slot per request and the CUDA-graph padding dummy's."""
    need = max_batch_size + CUDA_GRAPH_PADDING_DUMMY_SLOTS
    assert slots >= need, (
        f"the recurrent-state pools hold {slots} slots; max_batch_size {max_batch_size} and "
        f"{CUDA_GRAPH_PADDING_DUMMY_SLOTS} padding dummy need {need}"
    )


def check_step_buffers(g: PoolGeometry, width: int, int_conv, conv, int_idx) -> None:
    """MTP verify: one GDN layer's per-step conv windows `[rows, width, conv_dim, kernel - 1]` at
    the conv pool's dtype (promotion copies between them without converting), and the int32 rows
    `update_mamba_states` reads its sources from."""
    assert int_conv is not None, (
        "the runtime allocated no per-step conv buffer; a partially accepted draft cannot be "
        "rolled back"
    )
    _check_pool(
        int_conv, "per-step conv buffer", 2, (g.conv_dim, g.conv_kernel - 1), conv.dtype
    )
    assert int_conv.shape[1] == width, (
        f"the per-step conv buffer holds {int_conv.shape[1]} windows a request; a verify step "
        f"writes {width}"
    )
    assert int_idx is not None and int_idx.dim() == 1 and int_idx.dtype == torch.int32, (
        "the cache manager exposes no one-dimensional int32 intermediate_state_indices"
    )
    assert int_idx.shape[0] <= int_conv.shape[0], (
        f"intermediate_state_indices has {int_idx.shape[0]} rows for {int_conv.shape[0]} "
        "per-step conv rows"
    )


def check_replay_state(history, width, prev_accepted, cache_buf_idx, ssm, replay_slots) -> None:
    """The cached replay, manager-wide: the step width and history length, the state it replays
    into, and the per-slot bookkeeping, which covers every replay slot. The manager addresses the
    history by replay slots of its own, which need not be the recurrent pool's."""
    assert ssm.dtype in SSM_STATE_DTYPES, (
        f"the recurrent pool is {ssm.dtype}; this target replays into a bf16 state"
    )
    assert history == GDN_REPLAY_HISTORY, (
        f"replay_history_size {history}; the manager keeps {GDN_REPLAY_HISTORY} rows at "
        f"{MAX_VERIFY_WIDTH} or fewer rows a step"
    )
    assert 2 <= width <= min(MAX_VERIFY_WIDTH, history), (
        f"replay_step_width {width}; a verify step carries 2..{MAX_VERIFY_WIDTH} rows, never more "
        f"than the history ({history})"
    )
    for name, t in (("prev_num_accepted_tokens", prev_accepted), ("cache_buf_idx", cache_buf_idx)):
        assert t.dim() == 1 and t.shape[0] >= replay_slots and t.dtype == torch.int32, (
            f"{name} is {tuple(t.shape)} {t.dtype}; the kernel reads one int32 per replay slot "
            f"({replay_slots})"
        )


def check_replay_history(
    g: PoolGeometry, layer: int, history, replay_slots, old_x, old_B, old_dt
) -> None:
    """One GDN layer's replay history: `[replay slots, 2 halves, ...]` over its heads, addressed by
    `history` and the head geometry, never by the buffer's own shape."""
    for name, t in (("old_x", old_x), ("old_B", old_B), ("old_dt", old_dt)):
        assert t is not None, f"layer {layer}: the manager's layer cache carries no {name}"
        assert t.shape[0] >= replay_slots, (
            f"layer {layer}: the replay history {name} has {t.shape[0]} slots for "
            f"{replay_slots} replay slots"
        )
    x_tail = (2, history, g.num_v_heads, g.head_v_dim)
    b_tail = (2, history, g.num_k_heads, g.head_k_dim)
    _check_pool(old_x, f"layer {layer}: old_x", 1, x_tail, g.dtype)
    _check_pool(old_B, f"layer {layer}: old_B", 1, b_tail, g.dtype)
    _check_pool(old_dt, f"layer {layer}: old_dt", 1, (2, g.num_v_heads, history), torch.float32)


# ------------------------------------------------------------- the views ---


class KvPlanes(NamedTuple):
    """One layer's paged K/V views, `[slots, H_kv, tokens_per_block, head_dim]` each."""

    k: torch.Tensor
    v: torch.Tensor


class RankPools(NamedTuple):
    """The trunk's pool views from one manager. A view is a `TensorWrapper` over a raw device
    address that keeps no memory alive, so it is valid only for that manager."""

    pool_idx: dict  # attention layer -> pool offset (what thop_attention addresses)
    index_cache: dict  # attention layer -> QSA index plane
    position_cache: torch.Tensor  # the shared QSA position plane
    kv: dict  # attention layer -> `KvPlanes`
    conv: dict  # GDN layer -> conv state pool
    ssm: dict  # GDN layer -> recurrent state pool
    ple_state: tuple  # (PLE conv state, PLE n-gram id history)


class VerifyPools(NamedTuple):
    """The trunk manager's GDN buffers for an MTP verify step (the cached replay)."""

    state_indices: torch.Tensor  # intermediate_state_indices: the rows `update_mamba_states` reads
    conv_windows: dict  # GDN layer -> per-step conv windows
    replay: tuple  # `ReplayStateUpdateMetadata`: bookkeeping, step width, history length
    history: dict  # GDN layer -> (old_x, old_B, old_dt)


class DraftPools(NamedTuple):
    """The MTP draft layer's views in the separate draft manager."""

    pool_idx: int  # the draft layer's pool offset in that manager
    index_cache: torch.Tensor  # its QSA index plane
    position_cache: torch.Tensor  # that manager's position plane
    kv: KvPlanes


def _attention_views(cm, g: PoolGeometry, layer: int) -> tuple[torch.Tensor, KvPlanes]:
    """One attention layer's checked QSA index plane and paged K/V from `cm`."""
    index_cache = cm.get_index_k_buffer(layer)
    pool = cm.get_buffers(layer, kv_layout="HND")
    check_attention_pools(g, layer, index_cache, pool)
    return index_cache, KvPlanes(pool[:, 0], pool[:, 1])


def _check_own_planes(cm) -> None:
    assert getattr(cm, "qsa_side_planes_size", None) is None, (
        f"the manager packed the QSA index and position planes into one {cm.qsa_side_planes_size}-"
        "byte QSA_SIDE_PLANES page, which it does only when a plane's page could be the size of a "
        "K/V page (an FP8 or NVFP4 pool); this target binds a BF16 pool's planes as their own roles"
    )


_QSA_VIEWS = ("get_index_k_buffer", "get_qsa_position_buffer", "get_buffers", "layer_offsets")


def take_pools(cm, g: PoolGeometry, layers: PoolLayers) -> RankPools:
    """Every trunk pool view of `cm`, each checked against `g`.

    Reads no attention metadata: what depends on the step (pool ids, windows, the QSA selection
    width) is the binder's to check."""
    require(cm, _QSA_VIEWS, "reads the QSA index planes, the shared position plane and paged K/V")
    # `ple_layer_cache` exists only on the V2 hybrid manager; under V1 the PLE state silently does
    # not exist.
    require(
        cm,
        ("get_conv_states", "get_ssm_states", "conv_section_dims", "ple_layer_cache"),
        "reads the recurrent, conv and PLE pools",
    )
    require(cm, ("max_batch_size",), "sizes the recurrent-state slots it addresses")
    assert layers.draft not in cm.layer_offsets, (
        f"the trunk's manager maps the draft layer {layers.draft}; at tp1 the engine gives it a "
        "draft manager of its own"
    )
    _check_own_planes(cm)
    # thop_attention addresses a layer by its pool offset, not its ordinal among attention layers.
    pool_idx = {i: cm.layer_offsets[i] for i in layers.attention}
    position_cache = cm.get_qsa_position_buffer()
    check_position_plane(g, position_cache)
    index_cache, kv = {}, {}
    for i in layers.attention:
        index_cache[i], kv[i] = _attention_views(cm, g, i)

    check_conv_layout(g, cm.conv_section_dims)
    conv = {i: cm.get_conv_states(i) for i in layers.gdn}
    ssm = {i: cm.get_ssm_states(i) for i in layers.gdn}
    for i in layers.gdn:
        check_recurrent_pools(g, conv[i], ssm[i])

    ple_cache = cm.ple_layer_cache(layers.ple)
    assert ple_cache is not None, (
        f"no PLE lifecycle state for decoder layer {layers.ple}: the runtime allocated neither "
        "the dilated conv state nor the n-gram id history"
    )
    ple_conv, ple_ngram = ple_cache
    check_ple_pools(g, ple_conv, ple_ngram, conv[layers.ple])
    check_state_slots(cm.max_batch_size, ple_conv.shape[0])
    return RankPools(pool_idx, index_cache, position_cache, kv, conv, ssm, (ple_conv, ple_ngram))


def take_verify_pools(cm, g: PoolGeometry, pools: RankPools, max_draft_len: int) -> VerifyPools:
    """The trunk manager's GDN verify buffers under MTP with `max_draft_len` drafts, checked
    against `g` and the trunk's views `pools`."""
    require(
        cm,
        (
            "is_speculative",
            "mamba_layer_cache",
            "intermediate_state_indices",
            "get_replay_state_update_metadata",
            "use_gdn_mtp_replay",
            "use_gdn_flashinfer_ring_replay",
        ),
        "reads the GDN verify buffers of the cached replay",
    )
    assert cm.is_speculative(), "the manager allocated no speculative GDN state"
    assert not cm.use_gdn_mtp_replay, (
        "the manager runs the GDN MTP replay, which it selects for the stock "
        "Qwen3NextGatedDeltaNet mixer; this target verifies with the cached replay"
    )
    assert not cm.use_gdn_flashinfer_ring_replay, (
        "the manager keeps the FlashInfer ring history (TRTLLM_USE_GDN_FLASHINFER_REPLAY); this "
        "target replays the double-buffered history: leave it unset"
    )
    replay = cm.get_replay_state_update_metadata()
    assert replay is not None, (
        "the manager keeps per-step recurrent states (TRTLLM_USE_GDN_REPLAY=0), which this target "
        "does not bind; leave TRTLLM_USE_GDN_REPLAY unset for the cached replay"
    )
    width = max_draft_len + 1
    assert replay.replay_step_width == width, (
        f"the cached replay runs {replay.replay_step_width} rows a step; {max_draft_len} drafts "
        f"verify {width}"
    )
    # The history and its bookkeeping have replay slots of their own.
    replay_slots = replay.prev_num_accepted_tokens.shape[0]
    first = next(iter(pools.ssm.values()))
    check_replay_state(
        replay.replay_history_size,
        replay.replay_step_width,
        replay.prev_num_accepted_tokens,
        replay.cache_buf_idx,
        first,
        replay_slots,
    )
    state_indices = cm.intermediate_state_indices
    windows, history = {}, {}
    for i, conv in pools.conv.items():
        cache = cm.mamba_layer_cache(i)
        assert cache.intermediate_ssm is None, (
            f"layer {i}: the manager keeps per-step recurrent states beside the replay history"
        )
        check_step_buffers(g, width, cache.intermediate_conv_window, conv, state_indices)
        history[i] = (cache.old_x, cache.old_B, cache.old_dt)
        check_replay_history(g, i, replay.replay_history_size, replay_slots, *history[i])
        windows[i] = cache.intermediate_conv_window
    return VerifyPools(state_indices, windows, replay, history)


def take_draft_pools(cm, g: PoolGeometry, layer: int) -> DraftPools:
    """The draft layer's checked views in `cm`, the separate draft manager its step is handed."""
    require(cm, _QSA_VIEWS, "reads the draft layer's QSA index plane, position plane and paged K/V")
    layers = set(cm.layer_offsets)
    assert layers == {layer}, (
        f"the draft manager {type(cm).__name__} maps layers {sorted(layers)}; the MTP module's "
        f"attention is global layer {layer}, which a draft manager of its own holds alone"
    )
    _check_own_planes(cm)
    position_cache = cm.get_qsa_position_buffer()
    check_position_plane(g, position_cache)
    index_cache, kv = _attention_views(cm, g, layer)
    assert kv.k.shape[0] == index_cache.shape[0] == position_cache.shape[0], (
        f"the draft layer's K/V, index plane and position plane hold {kv.k.shape[0]}, "
        f"{index_cache.shape[0]} and {position_cache.shape[0]} slots; one block table addresses "
        "all three"
    )
    return DraftPools(cm.layer_offsets[layer], index_cache, position_cache, kv)


__all__ = [
    "CUDA_GRAPH_PADDING_DUMMY_SLOTS",
    "GDN_REPLAY_HISTORY",
    "MAX_VERIFY_WIDTH",
    "QSA_POSITION_AXES",
    "SSM_STATE_DTYPES",
    "DraftPools",
    "KvPlanes",
    "PoolGeometry",
    "PoolLayers",
    "RankPools",
    "VerifyPools",
    "check_attention_pools",
    "check_conv_layout",
    "check_ple_pools",
    "check_position_plane",
    "check_recurrent_pools",
    "check_replay_history",
    "check_replay_state",
    "check_state_slots",
    "check_step_buffers",
    "pool_geometry",
    "pool_layers",
    "require",
    "take_draft_pools",
    "take_pools",
    "take_verify_pools",
]
