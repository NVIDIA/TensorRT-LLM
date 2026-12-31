# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-load construction of the objects the options need.

`build_runtime` runs once, collectively on every TP rank, after the weights are loaded and
before any CUDA graph is captured. Nothing here runs in a forward: the ops it returns are
built, and the forward only launches them. An option the user set that cannot be honored
raises. A default option that cannot run (the host all-reduce failed to start) is turned off with one
warning that names it; every rank agrees on that, so no rank keeps what its peers lack.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from tensorrt_llm._utils import is_flashinfer_gdn_prefill_supported_arch
from tensorrt_llm.logger import logger

from .head.reduced_draft_head import ReducedVocabDraftHead, check_head_weight, load_draft_vocab
from .ops.comm.host_mailbox_allreduce import HostMailbox, HostMailboxError
from .ops.gemm.sm120_inproj_ba import BaWorkspace
from .options import (
    HOST_ALLREDUCE_MAX_TOKENS,
    HOST_ALLREDUCE_NUM_BLOCKS,
    Sm120Tp4Options,
    draft_vocab_ids,
)

# The GDN prefill runs on FlashInfer by default (as in Modeling V1). Set this variable to 0 to run the Triton
# chunk kernels instead, for example to compare the two backends. Any value other than 1 selects Triton.
# The switch is read once at load, in `use_flashinfer_gdn_prefill`.
GDN_PREFILL_ENV = "TLLM_USE_FLASHINFER_GDN_PREFILL"

# in_proj_ba rows per TP4 rank: 12 value heads x (b, a).
BA_OUT_FEATURES = 24


@dataclass
class Sm120Tp4Runtime:
    """The built option objects; a field is None when its option is off."""

    ba_workspace: Optional[BaWorkspace] = None
    host_allreduce: Optional[HostMailbox] = None
    draft_head: Optional[ReducedVocabDraftHead] = None

    def close(self) -> None:
        if self.host_allreduce is not None:
            self.host_allreduce.close()
            self.host_allreduce = None


@functools.lru_cache(maxsize=1)
def _flashinfer_has_gdn_prefill() -> bool:
    """True when the installed FlashInfer provides `chunk_gated_delta_rule`."""
    try:
        import flashinfer
    except ImportError:
        return False
    return hasattr(flashinfer, "chunk_gated_delta_rule")


def use_flashinfer_gdn_prefill(tp_rank: int = 0) -> bool:
    """True when the GDN prefill runs on FlashInfer: the switch is on (default), the GPU is one FlashInfer builds
    the kernel for, and FlashInfer is installed. The Triton chunk kernels run otherwise; only rank 0 logs the
    missing FlashInfer. Call it at load only."""
    if os.getenv(GDN_PREFILL_ENV, "1") != "1" or not is_flashinfer_gdn_prefill_supported_arch():
        return False
    if not _flashinfer_has_gdn_prefill():
        if tp_rank == 0:
            logger.warning(
                "qwen3_5 fp8 sm120 tp4: FlashInfer GDN prefill is not available; using the Triton chunk kernels"
            )
        return False
    return True


def describe_active(
    options: Sm120Tp4Options, runtime: Sm120Tp4Runtime, *, speculative: bool
) -> str:
    """One line naming which options are active in the built target, for the server log.

    Each entry is read from the built objects, not from the request, so a run's log shows what the
    forward will launch: ``host_allreduce`` is the mailbox kernel (NCCL above its row limit),
    ``ba_kernel`` the split-K b/a kernel (decode batches up to the row cutoff) and ``reduced_head`` the
    drafter's restricted-vocabulary argmax.
    """
    mailbox = runtime.host_allreduce
    head = runtime.draft_head
    state = {
        "host_allreduce": "off"
        if mailbox is None
        else f"on(max_tokens={HOST_ALLREDUCE_MAX_TOKENS},blocks={HOST_ALLREDUCE_NUM_BLOCKS})",
        "ba_kernel": "on" if runtime.ba_workspace is not None else "off",
        "reduced_head": "off"
        if head is None
        else f"on(ids/rank={head.m},"
        f"{'file=' + options.draft_vocab_file if options.draft_vocab_file else 'lowest_ids'})",
    }
    fields = " ".join(f"{k}={v}" for k, v in state.items())
    return f"qwen3_5 fp8 sm120 tp4 options: {fields} speculative={speculative}"


def _shared_draft_vocab(path: str, vocab_size: int, mapping, broadcast) -> list[int]:
    """Rank 0 reads and validates the draft vocabulary file and every rank takes that one result, so the ranks
    cannot hold different versions of a file that changes during startup (a shard's token ids and the
    all-gathered weight rows must come from the same list). A bad file raises the same error on every rank."""
    ids, error = None, None
    if mapping.tp_rank == 0:
        try:
            ids = load_draft_vocab(path, vocab_size)
        except (
            OSError,
            ValueError,
        ) as exc:  # an unreadable file must not leave the peers in the broadcast
            error = str(exc)
    ids, error = broadcast((ids, error))
    if error is not None:
        raise ValueError(error)
    return ids


def build_runtime(
    options: Sm120Tp4Options,
    *,
    mapping,
    hidden_size: int,
    vocab_size: int,
    device: torch.device,
    lm_head_weight: Optional[torch.Tensor],
    speculative: bool,
    broadcast: Callable[[object], object],
    all_gather: Optional[Callable[[torch.Tensor], torch.Tensor]],
    allreduce_fallback: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    enable_attention_dp: bool = False,
) -> Sm120Tp4Runtime:
    """Build what `options` asks for.

    ``lm_head_weight`` is this rank's vocab shard ``[vocab/tp, hidden]``; ``broadcast`` is a
    TP-group collective over python objects, ``all_gather`` the TP tensor
    all-gather (concatenation on dim 0) the reduced draft head uses at load and in forward;
    ``allreduce_fallback`` is the TP sum the host all-reduce runs above its row limit.
    """

    def fall_back(message: str) -> None:
        """One warning line (rank 0) naming a default option that cannot run; the target runs without it."""
        if mapping.tp_rank == 0:
            logger.warning(f"qwen3_5 fp8 sm120 tp4 default option {message}")

    # Everything that can be refused is checked before the mailbox registers host memory.
    draft_ids = None
    if options.reduced_draft_head:
        # The head is off by default, so it is on only when the user asked for it: every problem raises.
        if not speculative:
            raise ValueError(
                "the reduced draft head needs MTP or DFlash speculative decoding (no drafter runs)"
            )
        if lm_head_weight is None:
            raise ValueError(
                "the reduced draft head needs the lm_head weight shard, which is missing"
            )
        check_head_weight(lm_head_weight, mapping.tp_size, vocab_size)
        if options.draft_vocab_file is not None:
            draft_ids = _shared_draft_vocab(
                options.draft_vocab_file, vocab_size, mapping, broadcast
            )
        else:
            draft_ids = draft_vocab_ids(options, vocab_size)
            if len(draft_ids) < mapping.tp_size:
                raise ValueError(
                    f"draft_vocab_size={len(draft_ids)} cannot cover {mapping.tp_size} ranks"
                )
    runtime = Sm120Tp4Runtime()
    try:
        if options.ba_kernel:
            runtime.ba_workspace = BaWorkspace(BA_OUT_FEATURES, device)
        if options.host_allreduce:
            try:
                runtime.host_allreduce = HostMailbox.create(
                    mapping,
                    hidden_size,
                    HOST_ALLREDUCE_MAX_TOKENS,
                    HOST_ALLREDUCE_NUM_BLOCKS,
                    broadcast,
                    allreduce_fallback,
                    enable_attention_dp=enable_attention_dp,
                )
            except HostMailboxError as exc:
                # `create` raises it on every rank together (the group agrees on a startup failure), so the
                # ranks stay consistent when a default option falls back. Any other exception propagates.
                if options.explicit_on("host_allreduce"):
                    raise
                fall_back(f"host_allreduce is off: {type(exc).__name__}: {exc}")
        if draft_ids is not None:
            runtime.draft_head = ReducedVocabDraftHead(
                lm_head_weight,
                draft_ids,
                tp_rank=mapping.tp_rank,
                tp_size=mapping.tp_size,
                vocab_size=vocab_size,
                all_gather=all_gather,
            )
    except BaseException:
        runtime.close()  # a failed load must not leave the host registration behind
        raise
    if mapping.tp_rank == 0:
        logger.info(describe_active(options, runtime, speculative=speculative))
    return runtime
