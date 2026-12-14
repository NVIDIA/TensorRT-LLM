# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KV cache manager of the Kimi K3 SM107 Helix16 generation target: FP4 MLA KV, KDA checkpoints
and the drafter's private context layers.

:class:`K3UllCacheManager` is this tree's KDA hybrid cache manager (``KDAHybridCacheManagerV2``:
the FP4 MLA latent cache composed into the KV cache manager V2, the KDA recurrent state in its SSM
pools) with two changes. It serves generation servers only, and its constructor refuses what the
target does not serve: block reuse, KV pool rebalancing, more requests per step than the decode
chain serves (``g2608.validation.MAX_BATCH_SIZE``), no drafter layers (the standalone MLA drafter's
unified draft cache is the opt-in that adds them) and an FP4 MLA V layout other than the cutedsl
backend's dual copy, whose V^T sidecar the target's decode reads.

**KDA checkpoints.** The KDA states are kept in checkpoint mode for the ULL decode KDA kernels: one
``kda_ckpt`` buffer per layer and state slot holds the recurrent state after every verify position
and an extended conv page (layout: :mod:`.k3_ull_kda_checkpoints`), read at the slot's
accepted-draft count of the last verify. The live SSM / conv pools stay the persistent and
transferred state:

* checkpoint 0 and conv columns ``[0, W)`` are seeded from them (count reset to 0) when a
  disaggregated transfer completes (``seed_kda_replay_caches_for_disagg_gen``), in all local
  layers with one gather and one scatter per buffer kind when every kind's per-layer views are
  evenly spaced in their pool (as the V2 manager coalesces equal-size buffers), layer by layer
  otherwise;
* between verifies nothing is committed: the acceptance records the accepted drafts per slot
  (``update_mamba_states``, or the worker's fused accept, which writes the same count), and the
  next step's indices select that checkpoint.

The checkpoint buffers and the count (``prev_num_accepted_tokens``: the first int32 of a 16-byte
buffer on the first local KDA layer, as this tree's KDA manager keeps its replay count) are
buffers of the SSM layers' slots: they share the slot index and its life cycle with the live
state, and the manager budgets them with it (``_mamba_state_bytes_per_slot``,
``get_cache_size_per_token``). A slot's count is reset to 0 when a request takes the slot.

**The drafter's private context layers.** The DSpark drafter's context (one FP8 latent per token
and drafter layer) is kept in layers appended to this manager on the target's Helix ledger: global
page ``g`` on CP rank ``g % cp`` as its local page ``g // cp``, which is how the drafter shards
its context attention. They are not this tree's standalone draft layers: ``draft_layer_ids`` stays
empty (their ids are :attr:`K3UllCacheManager.k3_ull_draft_layer_ids`), so no draft history is
kept, transferred or restored, and the drafter starts every request cold. They form their own
layer group (the standalone-draft cache domain): no target layer group carries pools a context
server lacks, and the disaggregated page table names them with ids no peer uses, so a transfer
skips them. Their pages are the draft layer group's row of the step's ``kv_cache_block_offsets``
(``k3_ull_draft_pool_id``), at the page-index scale of the layers' ``get_buffers`` views. Every
request reserves ``max_draft_len + 1`` positions past its KV length for the drafter's block
(``_shared_draft_block_width``; the manager's standalone-draft reserve must cover it).

Public API
----------

``K3UllCacheManager`` (``manager`` below; ``layer_idx`` is the global model layer id of a local
KDA layer, as for ``mamba_layer_cache``):

``manager.uses_kda_checkpoints -> bool``
    True once the checkpoint pools are bound.
``manager.kda_checkpoint_views(layer_idx) -> K3UllKdaKernelViews(state_flat, conv_flat,
unit_bytes)``
    The layer's ULL decode flat views: ``state_flat`` [rows, H, V, K] in the SSM state dtype,
    ``conv_flat`` [conv_rows, 3 * H * K, W - 1 + num_spec] BF16, both with a row stride of
    ``unit_bytes`` bytes. Fixed addresses for the manager's lifetime.
``manager.kda_kernel_caches(layer_idx) -> list[Tensor]``
    ``[conv_flat, state_flat]``, the order the ULL decode KDA providers take as ``kv_cache``.
``manager.checkpoint_indices(state_indices, out_slots=None, out_accepted=None) ->
(slots, accepted)``
    For the requests whose manager slots are ``state_indices`` [n] (``mamba_metadata``'s
    generation state indices), the int32 ``spec_state_indices_tensor`` [n, 1 + num_spec] and
    ``num_accepted_tokens`` [n] (last verify's accepted drafts + 1) of every KDA layer. Device
    operations only (CUDA-graph capturable); ``out_*`` are written in place when given.
``manager.seed_kda_checkpoints(state_indices)``
    Checkpoint 0 and the committed conv window of every local layer from the live pools, count
    reset to 0.
``manager.commit_kda_checkpoints(state_indices)``
    The live pools of every local layer from the current checkpoints; the count is kept.
``manager.k3_ull_draft_layer_ids``, ``manager.k3_ull_draft_pool_id``,
``manager._shared_draft_block_width``
    The drafter's private context layers (global ids; ``get_buffers`` gives their FP8 views),
    their layer group's row in ``kv_cache_block_offsets`` and the positions each request reserves
    for the drafter's block.

``K3UllKdaState(manager)``: the chain's view of the manager (the ``kda_state`` of the chain):

* ``caches(layer_idx) -> [conv_flat, state_flat]`` (= ``manager.kda_kernel_caches``);
* ``kda_checkpoint_views(layer_idx) -> K3UllKdaKernelViews`` (= the manager's);
* ``indices(state_indices, slots, accepted) -> None``: ``state_indices`` int32/int64 [>= n]
  (``mamba_metadata.generation_state_indices[:n]``), ``slots`` int32 [n, 1 + num_spec] and
  ``accepted`` int32 [n] written in place (= ``manager.checkpoint_indices``);
* ``describe() -> str``.

``manager._speculative_state`` is the :class:`K3UllKdaCheckpointState`; its
``prev_num_accepted_tokens`` (= ``manager.prev_num_accepted_tokens``) is the int32 [slots] count of
accepted drafts (a strided view of the count buffer) that ``update_mamba_states`` / the fused
accept writes as ``num_accepted - 1`` and ``checkpoint_indices`` reads back as ``+ 1``. The
manager inherits ``update_mamba_states``, which records nothing else, so the worker may fuse it.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import List, NamedTuple, Optional

import torch

from tensorrt_llm._torch.attention_backend.fp4_mla import Fp4MlaVLayout
from tensorrt_llm._torch.pyexecutor.config_utils import mamba_effective_tp_size
from tensorrt_llm._torch.pyexecutor.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    Role,
    _get_draft_layer_sizes,
)
from tensorrt_llm._torch.pyexecutor.mamba_cache_manager import (
    _KDA_REPLAY_COUNT_BYTES,
    KDAHybridCacheManagerV2,
    MambaHybridCacheManagerV2,
    PythonMambaCacheManager,
    _get_local_mamba_cache_layout,
    _get_num_cuda_graph_padding_dummy_slots,
    _host_slots_to_device,
    _is_disagg_context_server,
    _mamba_regular_snapshot_interval,
    _mamba_snapshot_rule_counts,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BatchDesc,
    BufferConfig,
    DataRole,
    KVCacheDesc,
    LayerId,
)

from ...g2608.validation import MAX_BATCH_SIZE
from .k3_ull_kda_checkpoints import (
    KDA_CHECKPOINT_ROLE,
    KDACheckpointLayout,
    KDACheckpointViews,
    checkpoint_indices,
    checkpoint_position_rows,
    commit_kda_checkpoints,
    kda_checkpoint_layout,
    kda_checkpoint_views,
    seed_kda_checkpoints,
    seed_kda_checkpoints_stacked,
    stack_layer_views,
)

# The per-slot accepted-draft count role (the replay count of this tree's KDA manager).
_COUNT_ROLE = "prev_num_accepted_tokens"
# First disaggregated-transfer layer id of the drafter's private context layers: far above any id
# a peer derives from its model layers, so that no peer layer group matches them.
_PRIVATE_DRAFT_TRANSFER_ID_BASE = 1 << 24


def _stack_layers(views: list[torch.Tensor]) -> torch.Tensor | None:
    """``[layers, *shape]`` view of per-layer views at a constant spacing, or None: views of one
    storage by storage offset, the V2 manager's per-layer pool views (separate tensors over one
    allocation) by data pointer."""
    stacked = stack_layer_views(views)
    if stacked is None:
        stacked = _stack_pool_views(views)
    return stacked


def _stack_pool_views(views: list[torch.Tensor]) -> torch.Tensor | None:
    """One ``[layers, *shape]`` view of per-layer CUDA tensors whose data pointers are a constant
    positive number of elements apart, or None.

    The V2 manager wraps each layer's buffer of a pool in its own tensor; the equal-size buffers
    of a pool's slot are the layers' buffers in layer order, so the layers are evenly spaced
    within the pool's one allocation and the stacked view stays inside it.
    """
    if not views:
        return None
    ref = views[0]
    if ref.device.type != "cuda" or any(
        view.dtype != ref.dtype
        or view.device != ref.device
        or view.shape != ref.shape
        or view.stride() != ref.stride()
        for view in views[1:]
    ):
        return None
    if len(views) == 1:
        return ref.unsqueeze(0)
    itemsize = ref.element_size()
    step_bytes = views[1].data_ptr() - ref.data_ptr()
    if step_bytes <= 0 or step_bytes % itemsize:
        return None
    if any(
        view.data_ptr() != ref.data_ptr() + layer * step_bytes for layer, view in enumerate(views)
    ):
        return None
    with torch.cuda.device(ref.device):
        return convert_to_torch_tensor(
            TensorWrapper(
                ref.data_ptr(),
                ref.dtype,
                [len(views), *ref.shape],
                strides=[step_bytes // itemsize, *ref.stride()],
            )
        )


class _StackedSeedViews(NamedTuple):
    """What :meth:`K3UllKdaCheckpointState.seed_checkpoints` reads and writes, stacked over the
    local layers."""

    ckpt0: torch.Tensor  # [layers, slots, H, V, K] checkpoint 0
    vconv_window: torch.Tensor  # [layers, slots, conv_dim, W] conv columns [0, W)
    ssm: torch.Tensor  # [layers, slots, H, V, K] live recurrent states
    conv: torch.Tensor  # [layers, slots, conv_dim, W] live conv states


def estimate_kda_checkpoint_bytes_per_slot(model_config, mapping, **kwargs) -> int:
    """Rank-local checkpoint bytes per state slot (all local KDA layers and the count).

    ``kwargs`` are the manager estimator's: ``spec_config``, ``is_disagg``, ``is_draft`` and
    ``use_separate_draft_kv_cache``.
    """
    if _is_disagg_context_server(kwargs.get("is_disagg", False)):
        return 0
    spec_config = kwargs.get("spec_config")
    if spec_config is None:
        return 0
    params, local_layers, _ = _get_local_mamba_cache_layout(
        model_config,
        mapping,
        spec_config=spec_config,
        is_draft=kwargs.get("is_draft", False),
        use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
    )
    if not local_layers:
        return 0
    layout = kda_checkpoint_layout(
        spec_config.tokens_per_gen_step - 1,
        params.num_heads // mamba_effective_tp_size(mapping),
        params.head_dim,
        params.conv_kernel - 1,
        params.mamba_ssm_cache_dtype or params.dtype,
        params.dtype,
    )
    return local_layers * layout.nbytes + _KDA_REPLAY_COUNT_BYTES


class K3UllKdaCheckpointState:
    """KDA speculative state in checkpoint mode over the manager's V2 pools.

    ``prev_num_accepted_tokens`` is the int32 per-slot count of drafts the last verify accepted
    (a strided view of the count buffer); the acceptance writes it, the next step's indices read
    it back.
    """

    def __init__(self, num_speculative_tokens: int) -> None:
        self.num_speculative_tokens = num_speculative_tokens
        self.checkpoint_layout: KDACheckpointLayout | None = None
        self.checkpoint_views: list[KDACheckpointViews] = []
        self.checkpoint_slot_units = 0
        self.checkpoint_state_units = 0
        self.checkpoint_header_units = 0
        self.checkpoint_unit_bytes = 0
        self.prev_num_accepted_tokens: torch.Tensor | None = None
        self.pool_layers: list[dict] = []
        self._ssm_states: tuple[torch.Tensor, ...] = ()
        self._conv_states: tuple[torch.Tensor, ...] = ()
        self._position_rows: torch.Tensor | None = None
        self._stacked_seed: _StackedSeedViews | None = None

    def bind(
        self,
        layout: KDACheckpointLayout,
        raw_buffers: list[torch.Tensor],
        count: torch.Tensor,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        """Views of the layers' ``kda_ckpt`` buffers (``[slots, payload]`` uint8, in local layer
        order), the int32 per-slot count ``[slots]`` and the live pools' per-layer views."""
        if not raw_buffers:
            return
        if not len(raw_buffers) == len(ssm_states) == len(conv_states):
            raise RuntimeError("KDA checkpoint views must be bound for every local KDA layer")
        views = [kda_checkpoint_views(raw, layout) for raw in raw_buffers]
        units = {(v.unit_bytes, v.slot_units, v.state_units, v.header_units) for v in views}
        if len(units) > 1:
            raise RuntimeError("KDA checkpoint buffers of the local layers differ in slot stride")
        capacities = {v.ckpt.shape[0] for v in views}
        capacities |= {state.shape[0] for state in (*ssm_states, *conv_states)}
        capacities.add(count.shape[0])
        if len(capacities) > 1:
            raise RuntimeError(
                "KDA checkpoint buffers, the count and the live state differ in slot capacity"
            )
        self.checkpoint_layout = layout
        self.checkpoint_views = views
        (
            self.checkpoint_unit_bytes,
            self.checkpoint_slot_units,
            self.checkpoint_state_units,
            self.checkpoint_header_units,
        ) = units.pop()
        self.pool_layers = [
            {
                "kda_ckpt": v.ckpt,
                "kda_vconv": v.vconv,
                "kda_ckpt_kernel_caches": (v.conv_flat, v.state_flat),
            }
            for v in views
        ]
        self.prev_num_accepted_tokens = count
        self._ssm_states = tuple(ssm_states)
        self._conv_states = tuple(conv_states)
        self._position_rows = checkpoint_position_rows(views[0], count.device)
        self._stack_seed_views()
        logger.info(
            f"KDA checkpoints: {len(views)} layers x {count.shape[0]} slots x {layout.nbytes} B "
            f"({layout.state_dtype} state, {self.checkpoint_unit_bytes}-byte index rows)"
        )

    def _stack_seed_views(self) -> None:
        """Stack what :meth:`seed_checkpoints` touches, so that it runs on all layers with one
        gather and one scatter per buffer kind; None (seeding layer by layer) when a kind's
        per-layer views are not evenly spaced."""
        self._stacked_seed = None
        if not self._ssm_states:
            return
        window = self._conv_states[0].shape[-1]
        stacked = _StackedSeedViews(
            ckpt0=_stack_layers([views.ckpt[:, 0] for views in self.checkpoint_views]),
            vconv_window=_stack_layers(
                [views.vconv[..., :window] for views in self.checkpoint_views]
            ),
            ssm=_stack_layers(list(self._ssm_states)),
            conv=_stack_layers(list(self._conv_states)),
        )
        if any(view is None for view in stacked):
            logger.warning(
                "KDA checkpoints: the local layers' pool views are not evenly spaced; "
                "transferred requests are seeded layer by layer"
            )
            return
        self._stacked_seed = stacked
        logger.info(
            f"KDA checkpoints of transferred requests are seeded in all {len(self._ssm_states)} "
            "local KDA layers with one launch per buffer kind"
        )

    @torch.inference_mode()
    def seed_checkpoints(self, slots: torch.Tensor) -> None:
        """Checkpoint 0 and the conv window of ``slots`` in every layer from the live pools;
        their counts are reset to 0."""
        if self.prev_num_accepted_tokens is None or slots.numel() == 0:
            return
        slots = slots.long()
        self.prev_num_accepted_tokens.index_fill_(0, slots, 0)
        stacked = self._stacked_seed
        if stacked is not None:
            seed_kda_checkpoints_stacked(
                stacked.ckpt0, stacked.vconv_window, stacked.ssm, stacked.conv, slots
            )
            return
        for layer, (ssm, conv) in enumerate(zip(self._ssm_states, self._conv_states)):
            views = self.pool_layers[layer]
            seed_kda_checkpoints(views["kda_ckpt"], views["kda_vconv"], ssm, conv, slots)

    @torch.inference_mode()
    def commit_checkpoints(self, slots: torch.Tensor) -> None:
        """The live pools of ``slots`` in every layer from their current checkpoints; the counts
        are kept."""
        if self.prev_num_accepted_tokens is None or slots.numel() == 0:
            return
        slots = slots.long()
        for layer, (ssm, conv) in enumerate(zip(self._ssm_states, self._conv_states)):
            views = self.pool_layers[layer]
            commit_kda_checkpoints(
                views["kda_ckpt"],
                views["kda_vconv"],
                ssm,
                conv,
                slots,
                self.prev_num_accepted_tokens,
            )

    def checkpoint_indices(
        self,
        state_indices: torch.Tensor,
        out_slots: torch.Tensor | None = None,
        out_accepted: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """See :meth:`K3UllCacheManager.checkpoint_indices`."""
        if self._position_rows is None or self.prev_num_accepted_tokens is None:
            raise RuntimeError("KDA checkpoint indices need bound checkpoint views")
        return checkpoint_indices(
            state_indices,
            self.prev_num_accepted_tokens,
            self._position_rows,
            self.checkpoint_slot_units,
            out_slots,
            out_accepted,
        )

    def shutdown(self) -> None:
        self.checkpoint_views = []
        self.pool_layers = []
        self.prev_num_accepted_tokens = None
        self._ssm_states = ()
        self._conv_states = ()
        self._position_rows = None
        self._stacked_seed = None


class K3UllKdaKernelViews(NamedTuple):
    """One KDA layer's ULL decode flat views (see :meth:`K3UllCacheManager.kda_checkpoint_views`)."""

    state_flat: torch.Tensor
    conv_flat: torch.Tensor
    unit_bytes: int


class K3UllCacheManager(KDAHybridCacheManagerV2):
    """This tree's KDA hybrid manager with KDA checkpoints and the drafter's private context
    layers (see the module docstring)."""

    def __init__(self, *args, kda_replay_num_spec: Optional[int] = None, **kwargs) -> None:
        # kv_cache_config is the hybrid manager's tenth positional parameter.
        kv_cache_config = kwargs.get("kv_cache_config", args[9] if len(args) > 9 else None)
        if getattr(kv_cache_config, "enable_kv_pool_rebalance", False):
            raise ValueError(
                "KDA checkpoint views are bound once to the SSM pool's slot count: set "
                "kv_cache_config.enable_kv_pool_rebalance=False"
            )
        if getattr(kv_cache_config, "enable_block_reuse", False):
            raise ValueError("KDA checkpoints are not committed for reuse: disable block reuse")
        if kwargs.get("draft_num_layers", 0) and getattr(kv_cache_config, "pool_ratio", None):
            raise ValueError(
                "The drafter's private context layers form a layer group of their own, which a "
                "target kv_cache_config.pool_ratio does not cover: leave pool_ratio unset"
            )
        if kwargs.get("use_replay_state_update", False):
            raise ValueError("KDA checkpoints replace the replay state update")
        if kwargs.get("mamba_ssm_stochastic_rounding", False):
            raise ValueError("KDA checkpoints do not round the recurrent state stochastically")
        if _is_disagg_context_server(kwargs.get("is_disagg", False)):
            raise ValueError("the Kimi K3 Helix16 cache manager serves generation servers only")
        spec_config = kwargs.get("spec_config")
        if spec_config is None:
            raise ValueError("KDA checkpoints require speculative decoding")
        num_spec = spec_config.tokens_per_gen_step - 1
        if kda_replay_num_spec is not None and kda_replay_num_spec != num_spec:
            raise ValueError(
                f"KDA checkpoints keep 1 + {num_spec} states per slot, not "
                f"1 + {kda_replay_num_spec}"
            )
        max_batch_size = kwargs.get("max_batch_size")
        if max_batch_size is not None and max_batch_size > MAX_BATCH_SIZE:
            raise ValueError(
                f"The decode chain serves at most {MAX_BATCH_SIZE} requests per step: set "
                f"max_batch_size to at most {MAX_BATCH_SIZE} (got {max_batch_size})"
            )
        if not kwargs.get("draft_num_layers", 0):
            raise ValueError(
                "The drafter's context pages are private layers of this manager: enable the "
                "standalone MLA drafter's unified draft cache (TLLM_DSPARK_UNIFIED_MLA_DRAFT_CACHE=1)"
            )
        # The drafter's block: the positions each request reserves past its KV length.
        block_width = spec_config.max_draft_len + 1
        reserve = kwargs.get("draft_scratch_tokens", 0)
        if reserve < block_width:
            raise ValueError(
                f"The drafter's block needs {block_width} positions past each request's KV, but "
                f"the cache reserves {reserve} (draft_scratch_tokens)"
            )
        self._shared_draft_block_width = block_width
        self._kda_ckpt_state: K3UllKdaCheckpointState | None = None
        self.k3_ull_draft_layer_ids: tuple[int, ...] = ()
        self._k3_ull_draft_local_ids: frozenset[int] = frozenset()
        self.k3_ull_draft_pool_id: Optional[int] = None
        super().__init__(*args, kda_replay_num_spec=num_spec, **kwargs)
        layout = getattr(self, "fp4_mla_v_layout", None)
        if layout is not Fp4MlaVLayout.DUAL_COPY or getattr(self, "mla_v_head_dim", None) is None:
            raise ValueError(
                "The target's FP4 MLA decode reads the V^T sidecar of the cutedsl backend's "
                f"dual-copy layout (got layout {getattr(layout, 'value', layout)}, backend "
                f"{getattr(self, '_fp4_mla_storage_backend', None)})"
            )
        if self.k3_ull_draft_layer_ids:
            self._bind_private_draft_pool()
        self._pin_block_offset_tables()

    def _pin_block_offset_tables(self) -> None:
        """Keep the host tables of the step's block-offset copy in pinned memory.

        The FP4 MLA layout builds the pools' V offsets (``kv_offset``) with ``zeros_like``, which
        does not pin. This tree's one-launch block-offset copy (``TRTLLM_GEN_HOST_BUNDLE=1``:
        ``input_commit.copy_batch_block_offsets_from_host``) reads its host tables while it runs and
        takes pinned tables only; with an unpinned one every step falls back to the C++ copy (one
        CTA per pool and sequence). Same values, pinned.
        """
        if prefer_pinned() and not self.kv_offset.is_pinned():
            self.kv_offset = self.kv_offset.pin_memory()

    # ------------------------------------------------------------------ KDA checkpoints

    def _kda_checkpoint_layout(self) -> KDACheckpointLayout:
        """The per-slot payload of one local layer (raises for unsupported geometry / dtypes)."""
        heads, value_dim, key_dim = self.ssm_state_shape
        if value_dim != key_dim:
            raise ValueError("KDA checkpoints require equal value and key head dimensions")
        if list(self.conv_section_dims) != [heads * key_dim] * 3:
            raise ValueError("KDA checkpoints require [Q | K | V] conv sections of H * K channels")
        return kda_checkpoint_layout(
            self._kda_replay_num_spec,
            heads,
            key_dim,
            self.conv_state_shape[1],
            self.ssm_state_dtype,
            self.conv_state_dtype,
        )

    def _replay_layout(self) -> dict[str, tuple[torch.dtype, list[int]]]:
        # The base class builds the SSM layers' buffers (and the count on the first layer) and
        # budgets the slot from this layout.
        if not self._use_kda_replay_update or not self.local_num_mamba_layers:
            return {}
        return {KDA_CHECKPOINT_ROLE: (torch.uint8, [self._kda_checkpoint_layout().nbytes])}

    def _allocate_pool_replay_buffers(
        self, spec_config, cache_size: int, device: Optional[torch.device]
    ) -> bool:
        allocated = MambaHybridCacheManagerV2._allocate_pool_replay_buffers(
            self, spec_config, cache_size, device
        )
        self._kda_replay_layers = []
        self._kda_replay_seed_plan = None
        layout_map = self._replay_layout()
        if not layout_map:
            return allocated
        self._validate_replay_buffer_colocation(layout_map)
        layout = self._kda_checkpoint_layout()
        raw = [
            self._get_state_buffer(
                self.layer_offsets[layer_id],
                DataRole(KDA_CHECKPOINT_ROLE),
                torch.uint8,
                [layout.nbytes],
            )
            for layer_id in self.mamba_pp_layers
        ]
        self.prev_num_accepted_tokens = self._get_state_buffer(
            self.layer_offsets[self.mamba_pp_layers[0]],
            DataRole(_COUNT_ROLE),
            torch.int32,
            [_KDA_REPLAY_COUNT_BYTES // torch.int32.itemsize],
        )[..., 0]
        state = K3UllKdaCheckpointState(self._kda_replay_num_spec)
        state.bind(
            layout,
            raw,
            self.prev_num_accepted_tokens,
            list(self.all_ssm_states),
            list(self.all_conv_states),
        )
        self._kda_ckpt_state = state
        return True

    def _reset_kda_replay_slots(self, slots) -> None:
        # The base class resets nothing without its replay layers; a new slot's count is what the
        # checkpoints need reset.
        if self._kda_ckpt_state is None or self.prev_num_accepted_tokens is None:
            return
        device = self.prev_num_accepted_tokens.device
        if isinstance(slots, torch.Tensor) and slots.device.type != "cpu":
            slots = slots.to(device=device, dtype=torch.long, non_blocking=True)
        else:
            if isinstance(slots, torch.Tensor):
                slots = slots.tolist()
            if not slots:
                return
            slots = _host_slots_to_device(slots, device)
        if slots.numel():
            self.prev_num_accepted_tokens.index_fill_(0, slots, 0)

    @torch.inference_mode()
    def seed_kda_replay_caches_for_disagg_gen(self, request_ids: List[int]) -> None:
        """Seed the checkpoints of newly received requests from their transferred live state."""
        if self._kda_ckpt_state is None or self.local_num_mamba_layers == 0:
            return
        # As the base class: admission may resume a suspended cache into another slot before
        # prepare_resources refreshes the request-to-slot map, so take the slot from the cache.
        for request_id in request_ids:
            if request_id not in self._request_id_to_state_index:
                continue
            kv_cache = self.kv_cache_map.get(request_id)
            if kv_cache is None or not kv_cache.is_active:
                raise RuntimeError(f"Missing active KV cache while seeding request {request_id}")
            state_index = kv_cache.get_ssm_block_base_index(self.ssm_layer_group_id)
            if state_index < 0:
                raise RuntimeError(f"Invalid SSM state index while seeding request {request_id}")
            self._request_id_to_state_index[request_id] = state_index
        slots = sorted(
            {
                self._request_id_to_state_index[request_id]
                for request_id in request_ids
                if request_id in self._request_id_to_state_index
            }
        )
        if not slots:
            return
        device = self.prev_num_accepted_tokens.device
        self._kda_ckpt_state.seed_checkpoints(_host_slots_to_device(slots, device))

    def mamba_layer_cache(self, layer_idx: int):
        # The target's KDA layers read the checkpoints through the chain (K3UllKdaState); a
        # generic reader gets the live (committed) state.
        return PythonMambaCacheManager.State(
            conv=self.get_conv_states(layer_idx), temporal=self.get_ssm_states(layer_idx)
        )

    @property
    def _speculative_state(self) -> K3UllKdaCheckpointState | None:
        return self._kda_ckpt_state

    @property
    def uses_kda_checkpoints(self) -> bool:
        state = self._kda_ckpt_state
        return state is not None and bool(state.checkpoint_views)

    def _checkpoint_state(self) -> K3UllKdaCheckpointState:
        state = self._kda_ckpt_state
        if state is None or not state.checkpoint_views:
            raise RuntimeError("this cache manager keeps no KDA checkpoints on this rank")
        return state

    def kda_checkpoint_views(self, layer_idx: int) -> K3UllKdaKernelViews:
        """The ULL decode flat views of KDA layer ``layer_idx`` (global id)."""
        views = self._checkpoint_state().checkpoint_views[self.mamba_layer_offsets[layer_idx]]
        return K3UllKdaKernelViews(views.state_flat, views.conv_flat, views.unit_bytes)

    def kda_kernel_caches(self, layer_idx: int) -> list[torch.Tensor]:
        """``[conv_flat, state_flat]`` of KDA layer ``layer_idx`` (global id)."""
        views = self.kda_checkpoint_views(layer_idx)
        return [views.conv_flat, views.state_flat]

    def checkpoint_indices(
        self,
        state_indices: torch.Tensor,
        out_slots: torch.Tensor | None = None,
        out_accepted: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """int32 ``(spec_state_indices [n, 1 + num_spec], num_accepted_tokens [n])`` of the
        requests whose manager slots are ``state_indices`` [n]; device operations only."""
        return self._checkpoint_state().checkpoint_indices(state_indices, out_slots, out_accepted)

    def seed_kda_checkpoints(self, state_indices: torch.Tensor) -> None:
        """Checkpoint 0 and the conv window of every local layer from the live pools; counts
        reset to 0."""
        self._checkpoint_state().seed_checkpoints(state_indices)

    def commit_kda_checkpoints(self, state_indices: torch.Tensor) -> None:
        """The live pools of every local layer from the current checkpoints; counts kept."""
        self._checkpoint_state().commit_checkpoints(state_indices)

    # ------------------------------------------------------------------ cache budget

    @staticmethod
    def get_cache_size_per_token(
        model_config,
        mapping,
        *,
        max_batch_size: int,
        kv_cache_config,
        tokens_per_block: int = 32,
        max_seq_len: Optional[int] = None,
        **kwargs,
    ):
        """The hybrid manager's estimate with the checkpoint bytes of each state slot, and the
        drafter's context layers at one page per ledger block (this tree's estimate gives draft
        layers one page per CP rank)."""
        slope, intercept = MambaHybridCacheManagerV2.get_cache_size_per_token(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            **kwargs,
        )
        if mapping.has_cp_helix():
            slope -= (mapping.cp_size - 1) * sum(_get_draft_layer_sizes(**kwargs))
        bytes_per_slot = estimate_kda_checkpoint_bytes_per_slot(model_config, mapping, **kwargs)
        if not bytes_per_slot:
            return slope, intercept
        spec_config = kwargs.get("spec_config")
        resident_sequences = max_batch_size * mapping.pp_size
        dummy_slots = _get_num_cuda_graph_padding_dummy_slots(spec_config, max_batch_size) + int(
            mapping.enable_attention_dp
        )
        fixed_rules, _ = _mamba_snapshot_rule_counts(kv_cache_config, max_seq_len, tokens_per_block)
        intercept += (resident_sequences * (1 + fixed_rules) + dummy_slots) * bytes_per_slot
        interval = _mamba_regular_snapshot_interval(kv_cache_config, max_seq_len)
        if interval is not None:
            params, local_layers, _ = _get_local_mamba_cache_layout(
                model_config,
                mapping,
                spec_config=spec_config,
                is_draft=kwargs.get("is_draft", False),
                use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
            )
            state_bytes = local_layers * params.get_states_bytes_per_layer(mapping)
            slope += math.ceil((state_bytes + bytes_per_slot) / interval) - math.ceil(
                state_bytes / interval
            )
        return slope, intercept

    def _private_draft_copies_bytes_per_token(self) -> int:
        """Bytes per rank-local token this tree's cost model adds for a draft layer's page on
        every CP rank: the drafter's private layers hold one page per ledger block, as the
        target's layers do."""
        return (self._helix_cp_size - 1) * sum(self._draft_layer_sizes)

    def _attention_cache_bytes_per_token(self) -> int:
        return (
            super()._attention_cache_bytes_per_token()
            - self._private_draft_copies_bytes_per_token()
        )

    def _get_runtime_cache_size_components(self) -> tuple[int, int, int]:
        context, generation, per_request = super()._get_runtime_cache_size_components()
        copies = self._private_draft_copies_bytes_per_token()
        return context - copies, generation - copies, per_request

    # ------------------------------------------------------------------ drafter context layers

    def _append_standalone_draft_layers(
        self,
        config,
        *,
        num_kv_heads: int,
        head_dim: int,
        dtype,
        kv_factor: int,
        register_model_layers: bool = True,
    ):
        """Append the drafter's context layers as private layers on the Helix ledger (see the
        module docstring): no page expansion, no standalone-draft registration, a layer group of
        their own, and the base class's per-request reserve of the drafter's scratch positions."""
        del register_model_layers
        if not self._draft_layer_sizes:
            return config
        # The unified draft layers exist with the C++ backend only, which defines the domain.
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheDomain

        first_global_id = max(self.pp_layers, default=-1) + 1
        first_local_id = len(config.layers)
        self._draft_registered_as_model_layers = False
        padding = first_local_id - len(self.dtype_per_layer)
        if padding < 0:
            raise RuntimeError("the per-layer cache arrays are longer than the layer list")
        num_draft_layers = len(self._draft_layer_sizes)
        self.dtype_per_layer.extend([self.dtype] * padding + [dtype] * num_draft_layers)
        self.kv_factor_per_layer.extend([self.kv_factor] * padding + [kv_factor] * num_draft_layers)
        self.num_kv_heads_per_layer.extend([0] * padding + [num_kv_heads] * num_draft_layers)
        self.head_dim_per_layer.extend([0] * padding + [head_dim] * num_draft_layers)
        self.k3_ull_draft_layer_ids = tuple(
            range(first_global_id, first_global_id + num_draft_layers)
        )
        self._k3_ull_draft_local_ids = frozenset(
            range(first_local_id, first_local_id + num_draft_layers)
        )
        layers = list(config.layers)
        for offset, global_id in enumerate(self.k3_ull_draft_layer_ids):
            local_id = first_local_id + offset
            layers.append(
                AttentionLayerConfig(
                    layer_id=LayerId(local_id),
                    buffers=[
                        BufferConfig(
                            role=role,
                            size=KVCacheManagerV2.get_layer_bytes_per_token(self, local_id, role)
                            * self.tokens_per_block,
                        )
                        for role in KVCacheManagerV2._get_buffer_roles_for_layer(self, local_id)
                    ],
                    sliding_window_size=self.draft_retention_window_size,
                    cache_domain=CacheDomain.STANDALONE_DRAFT,
                )
            )
            self.layer_offsets[global_id] = local_id

        reserve = self._standalone_draft_reserve

        def reserve_scratch(batch: BatchDesc) -> BatchDesc:
            return BatchDesc(
                [
                    KVCacheDesc(
                        capacity=desc.capacity + (reserve if desc.capacity else 0),
                        history_length=desc.history_length,
                    )
                    for desc in batch.kv_caches
                ],
                system_prompt_length=batch.system_prompt_length,
            )

        logger.info(
            f"Kimi K3 DSpark: {num_draft_layers} private drafter context layers (ids "
            f"{list(self.k3_ull_draft_layer_ids)}, {num_kv_heads} x {head_dim} x {kv_factor} "
            f"{dtype}) on the Helix ledger, {reserve} reserved positions per request"
        )
        return replace(
            config,
            layers=layers,
            constraints=[reserve_scratch(batch) for batch in config.constraints],
            typical_step=reserve_scratch(config.typical_step)
            if config.typical_step is not None
            else None,
        )

    def _is_private_draft_layer(self, local_layer_idx: int) -> bool:
        return int(local_layer_idx) in self._k3_ull_draft_local_ids

    def _is_local_mamba_layer(self, local_layer_idx: int) -> bool:
        if self._is_private_draft_layer(local_layer_idx):
            return False
        return super()._is_local_mamba_layer(local_layer_idx)

    def _get_pool_roles(self, pool_id: int):
        if self._is_private_draft_layer(int(self.impl.layer_grouping[pool_id][0])):
            return KVCacheManagerV2._get_pool_roles(self, pool_id)
        return super()._get_pool_roles(pool_id)

    def _bind_private_draft_pool(self) -> None:
        """Index the drafter layers' row of ``kv_cache_block_offsets`` at their page-index scale
        (this tree's FP4 MLA layout indexes the rows of its own pools only), and name the layers
        in the disaggregated page table with ids no peer uses."""
        local_ids = sorted(self._k3_ull_draft_local_ids)
        pool_ids = {int(self.layer_to_pool_mapping_dict[local]) for local in local_ids}
        if len(pool_ids) != 1:
            raise RuntimeError(
                f"the drafter's context layers must form one layer group, got {sorted(pool_ids)}"
            )
        pool_id = pool_ids.pop()
        if {int(layer) for layer in self.impl.layer_grouping[pool_id]} != set(local_ids):
            raise RuntimeError("the drafter's context layer group holds other layers")
        converters = [
            self.impl.get_page_index_converter(LayerId(local), Role.KEY) for local in local_ids
        ]
        scales = {int(converter.scale) for converter in converters}
        if len(scales) != 1 or any(int(converter.expansion) != 1 for converter in converters):
            raise RuntimeError("the drafter's context layers need one unexpanded page geometry")
        scale = scales.pop()
        self.index_scales[pool_id] = scale
        self._index_scale_ints = self.index_scales.tolist()
        self.kv_offset[pool_id] = 0
        self.k3_ull_draft_pool_id = pool_id

        layout_global_ids = getattr(self, "get_disagg_global_layer_ids", None)
        if not callable(layout_global_ids):
            raise RuntimeError(
                "the Kimi K3 Helix16 cache manager needs the FP4 MLA cache layout (NVFP4 KV)"
            )
        private = frozenset(local_ids)

        def get_disagg_global_layer_ids(layer_group_id: int) -> list[int]:
            group = [int(layer) for layer in self.impl.layer_grouping[layer_group_id]]
            if private.issuperset(group):
                return [_PRIVATE_DRAFT_TRANSFER_ID_BASE + layer for layer in group]
            if private.intersection(group):
                raise RuntimeError("the drafter's context layers share a layer group")
            return list(layout_global_ids(layer_group_id))

        self.get_disagg_global_layer_ids = get_disagg_global_layer_ids
        logger.info(
            f"Kimi K3 DSpark: drafter context in layer group {pool_id}, page-index scale "
            f"{scale}, block width {self._shared_draft_block_width}"
        )

    def shutdown(self):
        if self._kda_ckpt_state is not None:
            self._kda_ckpt_state.shutdown()
        self._kda_ckpt_state = None
        super().shutdown()


class K3UllKdaState:
    """The ULL decode chain's KDA state in a :class:`K3UllCacheManager`.

    ``caches(layer)``: ``[conv_flat, state_flat]`` of the layer (fixed addresses, bound before
    capture). ``indices(state_indices, slots, accepted)``: the step's ``spec_state_indices_tensor``
    [n, 1 + num_spec] and ``num_accepted_tokens`` [n] of the requests' manager slots, written in
    place (device ops, CUDA-graph safe). Nothing is committed after the acceptance: the
    recorded count is what the next step's indices read.
    """

    def __init__(self, manager: K3UllCacheManager) -> None:
        if not getattr(manager, "uses_kda_checkpoints", False):
            raise RuntimeError(f"{type(manager).__name__} keeps no KDA checkpoints")
        self.manager = manager

    def caches(self, layer: int) -> list[torch.Tensor]:
        return self.manager.kda_kernel_caches(layer)

    def kda_checkpoint_views(self, layer: int) -> K3UllKdaKernelViews:
        return self.manager.kda_checkpoint_views(layer)

    def indices(
        self, state_indices: torch.Tensor, slots: torch.Tensor, accepted: torch.Tensor
    ) -> None:
        """The first ``slots.shape[0]`` requests of ``state_indices``."""
        self.manager.checkpoint_indices(state_indices[: slots.shape[0]], slots, accepted)

    def describe(self) -> str:
        return f"manager checkpoints ({type(self.manager).__name__})"


__all__ = [
    "K3UllCacheManager",
    "K3UllKdaCheckpointState",
    "K3UllKdaKernelViews",
    "K3UllKdaState",
    "estimate_kda_checkpoint_bytes_per_slot",
]
