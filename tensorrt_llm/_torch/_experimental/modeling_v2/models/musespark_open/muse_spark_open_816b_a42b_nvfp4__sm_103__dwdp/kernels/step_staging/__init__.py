# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``step_staging``: the work between two decode CUDA graphs as at most two launches, under attention DP.

Adopted from the sm103 TEP target (``runtime.py`` ``StepInputStaging`` / ``SampleStoreWriter`` and
``ops/runtime/step_commit.py``, imported unchanged; their docstrings hold the design): while the executor prepares a
steady decode step (graph replay, generation rows only, every row carrying the previous step's device tensors) the
host-to-device writes and device gathers of the built-in prepare are recorded as descriptors and issued as ONE launch
right after the prepare (the block-offset copy over the readable columns ``ceil(capacity / tokens_per_block) + 1``
only); the sampler store's four ``index_copy_`` and three device-to-host snapshots become one launch. The recorded
values are the built-in prepare's own (its Python runs unchanged; only device writes are rerouted): bitwise by
construction.

Served chain (one traced rank): the decode graphs are separated by 279 us of GPU idle
time in which ~40 serialized small operations run -- on the sampler stream 4 index kernels and 3 copies, then on the
prepare stream ~30 copies / index kernels and ``copyBatchBlockOffsetsToDeviceKernel`` (66-74 us, one CTA reading every
``max_blocks_per_seq`` column of every pool row from pinned memory). The host issues all of them ~46 ms ahead, so the
gap is device-side serialization.

The TEP target's ``StepInputStaging.ineligible`` refuses attention DP. The port (``AdpStepInputStaging``) keeps every
other refusal and replaces that one by an audit of the attention-DP statements of the prepare window
(``pyexecutor/engine/runners/decoder/runner.py`` ``_prepare_tp_inputs``):

* ``_get_all_rank_num_tokens_and_spec_counts``: one host all-gather of Python integers (``tp_cp_allgather_int64``);
  no device write, and nothing it reads is a recorded destination. Refused here when context parallelism is on (its
  other branch is not audited).
* the attention-DP padding (``get_padding_params``): ``input_ids_cuda`` / ``position_ids_cuda`` ``[total, padded)``
  filled natively, disjoint from every recorded write (those cover ``[0, total)``), and read only by the replay after
  ``end``; ``attn_metadata.padded_num_tokens`` set makes the static-input mirror decline, so the replay copies them.
* ``attn_metadata.all_rank_num_tokens`` and ``set_spec_metadata_all_rank_num_tokens``: host fields.
* the CUDA-graph padding rows of an attention-DP batch run the same write sites as real rows (the TEP batch has them
  too); an attention-DP dummy step is refused (``is_dummy``).

The DFlash statements of the window are this tree's ``speculative/dflash.py`` ``DFlashSpecMetadata.prepare``: its two
device writes (batch indices, slot map) are stager sites; ``_write_ctx_len`` writes the drafter's length / base
buffers from host values natively (no recorded destination, no read of one). The served sm103 KV cache manager is this
tree's ``KVCacheManagerV2`` (``kv_slot_colocate`` is excluded on sm103: ``SM103_EXCLUDED_PATHS``), per-pool page tables
(``copy_batch_block_offsets_to_device``, the kernel in the trace); the BLOCKS descriptor is that kernel's transform. The
staged launch runs on the current stream; a manager whose copy stream is another stream is declined here (the native
copy would be ordered on its own stream).

Shadow arm (``MUSESPARK_OPEN_DEP8_STEP_STAGING_SHADOW=1``, diagnostic, lossless): every write the stager would record
is recorded with its destination moved into a shadow copy of the destination's storage and the write is handed back,
so the built-in statement runs live; at ``end`` the shadow launch runs after every native write of the window (same
stream) and the recorded words of the shadow and the live buffers are compared on the device (block offsets: the
staged columns). It also checks that the staged block columns cover ``ceil(max kv_len / tokens_per_block) + 1``.
Counts are logged every ``SHADOW_LOG_EVERY`` windows (one host read of the mismatch counter). The static-input mirror
is off in the shadow arm (the replay copies).

Engagement (INFO, once per process): ``step_staging: first staged prepare`` (descriptors, block columns, static
inputs mirrored, fallbacks), ``step_staging: first sampler store write``; counters every ``COUNTS_EVERY`` windows.
"""

from __future__ import annotations

import importlib
import math
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

from ... import dispatch as _dispatch

#: The sm103 TEP target (the same package ``gen_levers.TEP_PACKAGE`` names).
TEP_PACKAGE = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep"
)
_tep = importlib.import_module(TEP_PACKAGE + ".runtime")
_sc = importlib.import_module(TEP_PACKAGE + ".ops.runtime.step_commit")

SHADOW_ENV = "MUSESPARK_OPEN_DEP8_STEP_STAGING_SHADOW"
#: Windows between two shadow count lines.
SHADOW_LOG_EVERY = 100
#: Staged windows between two counter lines.
COUNTS_EVERY = 1000

#: The TEP target's ``ineligible`` reasons from its attention-DP refusal on, in its order: the port evaluates the ones
#: after "attention DP" itself (``adp_tail_reason``), since the TEP target's first failing check hides them. A test pins
#: this tuple against the TEP target's source.
TEP_REASONS_FROM_ADP = (
    "attention DP",
    "overlap scheduler off",
    "beam search",
    "helix",
    "pipeline parallelism",
    "no spec metadata",
)


def shadow_enabled(environ=os.environ) -> bool:
    return environ.get(SHADOW_ENV, "") == "1"


def adp_tail_reason(runner: Any, spec_metadata: Any, pp_size: int) -> Optional[str]:
    """The TEP target's checks after its attention-DP refusal (``TEP_REASONS_FROM_ADP[1:]``), then the port's own
    (context parallelism under attention DP: ``_get_all_rank_num_tokens_and_spec_counts``' unaudited branch)."""
    cfg = runner._config
    checks = (
        (cfg.disable_overlap_scheduler, "overlap scheduler off"),
        (runner.use_beam_search, "beam search"),
        (runner.mapping.has_cp_helix(), "helix"),
        (getattr(runner.mapping, "pp_size", 1) > 1 or pp_size > 1, "pipeline parallelism"),
        (spec_metadata is None, "no spec metadata"),
        (getattr(runner.mapping, "cp_size", 1) > 1, "context parallelism (attention DP)"),
    )
    for failed, reason in checks:
        if failed:
            return reason
    return None


class _ShadowBook:
    """Shadow copies of the live destinations' storages, and the per-window comparison of the recorded words."""

    def __init__(self) -> None:
        #: (live address, end, int32 view of the live storage, its shadow: int32 of the same size)
        self._spans: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
        self._mismatch: Optional[torch.Tensor] = None
        self._keep: List[Any] = []
        self.windows = 0
        self.words = 0
        self.bound_violations = 0
        self.declined = 0

    def register(self, t: torch.Tensor) -> None:
        storage = t.untyped_storage()
        lo, nbytes = storage.data_ptr(), storage.nbytes()
        for a, b, _, _ in self._spans:
            if a <= lo and lo + nbytes <= b:
                return
        if nbytes % 4:
            raise RuntimeError(
                "step_staging shadow: a destination storage is not whole 32-bit words"
            )
        live = torch.empty(0, dtype=torch.int32, device=t.device).set_(
            storage, 0, (nbytes // 4,), (1,)
        )
        self._spans.append((lo, lo + nbytes, live, torch.zeros_like(live)))

    def translate(self, addr: int, nbytes: int) -> int:
        for lo, hi, _, shadow in self._spans:
            if lo <= addr and addr + nbytes <= hi:
                return shadow.data_ptr() + (addr - lo)
        raise RuntimeError(
            f"step_staging shadow: write at {addr:#x} ({nbytes} B) outside every registered storage"
        )

    def compare(self, ranges: List[Tuple[int, int]]) -> None:
        """Count, on the device, the int32 words of ``ranges`` ((live address, bytes)) whose shadow differs."""
        if not ranges:
            return
        if self._mismatch is None:
            self._mismatch = torch.zeros(1, dtype=torch.int64, device=self._spans[0][2].device)
        per_span: Dict[int, List[np.ndarray]] = {}
        for addr, nbytes in ranges:
            for k, (lo, hi, _, _) in enumerate(self._spans):
                if lo <= addr and addr + nbytes <= hi:
                    first = (addr - lo) // 4
                    per_span.setdefault(k, []).append(
                        np.arange(first, first + nbytes // 4, dtype=np.int64)
                    )
                    break
            else:
                raise RuntimeError(
                    f"step_staging shadow: compare range at {addr:#x} not registered"
                )
        keep = []
        for k, parts in per_span.items():
            _, _, live, shadow = self._spans[k]
            idx_host = maybe_pin_memory(torch.from_numpy(np.unique(np.concatenate(parts))))
            idx = idx_host.to(live.device, non_blocking=True)
            keep.append(idx_host)
            self._mismatch += (live.index_select(0, idx) != shadow.index_select(0, idx)).sum()
            self.words += int(idx_host.numel())
        # The pinned index tensors stay referenced until later windows' copies have certainly run.
        self._keep.append(keep)
        if len(self._keep) > 8:
            self._keep.pop(0)

    def mismatches(self) -> int:
        return 0 if self._mismatch is None else int(self._mismatch.item())


class _StagedPrepareStager(_tep._PrepareStager):
    """The TEP target's window plus the port's guard (the manager's copy stream) and the engagement line."""

    def __init__(
        self, staging, counts, runner, attn_metadata, spec_metadata, source: "AdpStepInputStaging"
    ):
        super().__init__(staging, counts, runner, attn_metadata, spec_metadata)
        self._source = source

    def block_offsets(self, manager, dst, request_ids, beam_width, num_contexts, num_seqs) -> bool:
        stream = getattr(manager, "_stream", None)
        if stream is not None and stream.cuda_stream != torch.cuda.current_stream().cuda_stream:
            if self._after_decline():
                return False
            return self._decline("block offsets: the manager copies on another stream")
        return super().block_offsets(manager, dst, request_ids, beam_width, num_contexts, num_seqs)

    def end(self, inputs: dict) -> None:
        staged = self.staging.num
        super().end(inputs)
        self._source.after_window(self, staged)


class _ShadowStager(_StagedPrepareStager):
    """The shadow arm's window: records into shadow storages and hands every write back to the built-in statement."""

    def __init__(
        self, staging, counts, runner, attn_metadata, spec_metadata, source, book: _ShadowBook
    ):
        super().__init__(staging, counts, runner, attn_metadata, spec_metadata, source)
        self._book = book
        self._ranges: List[Tuple[int, int]] = []

    def _register(self, t: torch.Tensor) -> None:
        self._book.register(t)

    def _dst(self, addr: int, nbytes: int) -> int:
        self._ranges.append((addr, nbytes))
        return self._book.translate(addr, nbytes)

    def copy(self, dst, src) -> bool:
        if not self._after_decline() and dst.is_cuda:
            self._register(dst)
        super().copy(dst, src)
        return False

    def overlap_inputs(self, runner, **kwargs) -> bool:
        if not self._after_decline():
            for name in (
                "previous_pos_id_offsets_cuda",
                "previous_kv_lens_offsets_cuda",
                "input_ids_cuda",
                "draft_tokens_cuda",
                "previous_batch_indices_cuda",
                "previous_pos_indices_cuda",
            ):
                t = getattr(runner, name, None)
                if isinstance(t, torch.Tensor) and t.is_cuda:
                    self._register(t)
        super().overlap_inputs(runner, **kwargs)
        return False

    def block_offsets(self, manager, dst, request_ids, beam_width, num_contexts, num_seqs) -> bool:
        if not self._after_decline() and dst.is_cuda:
            self._register(dst)
        recorded = super().block_offsets(
            manager, dst, request_ids, beam_width, num_contexts, num_seqs
        )
        if recorded and self.block_cols is not None:
            kv_lens = getattr(self.attn_metadata, "kv_lens", None)
            if kv_lens is not None and num_seqs > 0:
                need = math.ceil(int(kv_lens[:num_seqs].max()) / int(manager.tokens_per_block)) + 1
                if self.block_cols < min(need, int(manager.host_kv_cache_block_offsets.shape[3])):
                    self._book.bound_violations += 1
        return False

    def end(self, inputs: dict) -> None:
        self._close()
        self.staging.launch()
        self._static = None
        if self.declined:
            self._book.declined += 1
        self._book.compare(self._ranges)
        self._book.windows += 1
        if self._book.windows % SHADOW_LOG_EVERY == 0 or self._book.windows == 1:
            logger.info(
                f"{_dispatch.TAG} dep8 gen lever step_staging shadow: windows {self._book.windows}, words compared "
                f"{self._book.words}, mismatches {self._book.mismatches()}, block-column bound violations "
                f"{self._book.bound_violations}, windows with fallbacks {self._book.declined} (last {self.declined})"
            )
        self._source.after_window(self, self.staging.num)


class AdpStepInputStaging(_tep.StepInputStaging):
    """``StepInputStaging`` with the attention-DP refusal replaced by the audited tail (module docstring)."""

    def __init__(self, pp_size: int = 1, shadow: bool = False):
        super().__init__(pp_size)
        self.shadow = bool(shadow)
        self._book = _ShadowBook() if self.shadow else None
        self.windows = 0

    def ineligible(
        self,
        runner,
        requests,
        attn_metadata,
        spec_metadata,
        new_tensors_device,
        graph_replay,
        is_dummy,
        enable_spec_decode,
        promoted,
    ) -> Optional[str]:
        reason = super().ineligible(
            runner,
            requests,
            attn_metadata,
            spec_metadata,
            new_tensors_device,
            graph_replay=graph_replay,
            is_dummy=is_dummy,
            enable_spec_decode=enable_spec_decode,
            promoted=promoted,
        )
        if reason != TEP_REASONS_FROM_ADP[0]:
            return reason
        return adp_tail_reason(runner, spec_metadata, self.pp_size)

    def begin_if_eligible(
        self,
        runner,
        requests,
        attn_metadata,
        spec_metadata,
        new_tensors_device,
        *,
        graph_replay,
        is_dummy,
        enable_spec_decode,
        promoted,
    ):
        window = super().begin_if_eligible(
            runner,
            requests,
            attn_metadata,
            spec_metadata,
            new_tensors_device,
            graph_replay=graph_replay,
            is_dummy=is_dummy,
            enable_spec_decode=enable_spec_decode,
            promoted=promoted,
        )
        if window is None:
            return None
        # The TEP target's window (already set as the targets' stager) is replaced by the port's: same state.
        window._close()
        if self.shadow:
            return _ShadowStager(
                self.staging, self.counts, runner, attn_metadata, spec_metadata, self, self._book
            )
        return _StagedPrepareStager(
            self.staging, self.counts, runner, attn_metadata, spec_metadata, self
        )

    def after_window(self, window: _StagedPrepareStager, staged: int) -> None:
        self.windows += 1
        if self.windows == 1:
            mbps = getattr(
                getattr(window.attn_metadata, "kv_cache_block_offsets", None), "shape", (0, 0, 0, 0)
            )[-1]
            logger.info(
                f"{_dispatch.TAG} dep8 gen lever step_staging: first staged prepare ({staged} descriptors, block "
                f"columns {window.block_cols} of {mbps} for {window.block_seqs} rows, static inputs mirrored "
                f"{window.static_inputs() is not None}, fallbacks {window.declined}, shadow {self.shadow})"
            )
        if self.windows % COUNTS_EVERY == 0:
            logger.info(f"{_dispatch.TAG} dep8 gen lever step_staging: counts {dict(self.counts)}")


class StagedSampleStoreWriter(_tep.SampleStoreWriter):
    """The TEP target's ``SampleStoreWriter`` with the engagement line."""

    def __init__(self, pp_size: int = 1):
        super().__init__(pp_size)
        self.writes = 0

    def store_and_copy_out(
        self,
        sampler,
        slots,
        new_tokens,
        next_new_tokens,
        new_tokens_lens,
        next_draft_tokens,
        verify_lens,
    ):
        out = super().store_and_copy_out(
            sampler,
            slots,
            new_tokens,
            next_new_tokens,
            new_tokens_lens,
            next_draft_tokens,
            verify_lens,
        )
        if out is not None:
            self.writes += 1
            if self.writes == 1:
                logger.info(
                    f"{_dispatch.TAG} dep8 gen lever step_staging: first sampler store write "
                    f"({len(slots)} slots, one launch)"
                )
        return out


def install(text_model: Any, model_config: Any, environ=os.environ) -> Dict[str, Any]:
    """Build the lever's ``RuntimeHooks`` fields and put them on ``text_model._d8_runtime_extra`` (the shell's
    ``runtime_hooks`` merges them). Compiles the launch kernel now (before any CUDA-graph capture). Idempotent."""
    extra = getattr(text_model, "_d8_runtime_extra", None)
    if extra:
        return extra
    mapping = getattr(model_config, "mapping", None)
    pp_size = int(getattr(mapping, "pp_size", 1) or 1)
    shadow = shadow_enabled(environ)
    extra = {
        "step_input_stager": AdpStepInputStaging(pp_size, shadow=shadow),
        "sampler_store_writer": StagedSampleStoreWriter(pp_size),
    }
    _sc.warm_up()
    text_model._d8_runtime_extra = extra
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever step_staging: step input staging (attention-DP port of the TEP "
        f"StepInputStaging) and sampler store writer, pp_size={pp_size}, shadow {shadow} (GEN LEVER, bitwise)"
    )
    return extra
