# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_MSA_WS_EARLY: the Q8KV4 decode reader's per-step history scheduler is built on a side stream at the start of the
forward instead of between the first layer's qkv GEMM and its reader.

``msa_nvfp4_decode_workspace`` (the MSA metadata) builds the scheduler once per forward, at the first sparse layer's
reader: a sub, a div, a clamp, a zero and a cub scan of the step's corrected KV lengths, six launches on the critical
path right before that reader. Those lengths are final once the step's KV-length correction has run, which is before
the model forward starts, so ``begin`` forks a side stream there, builds the workspace with the reader's key (the step's
request count and the metadata's worst-case score tiles) and makes the first ``msa_nvfp4_decode_workspace`` call of the
forward wait on it; that call then returns the cached workspace. The same build on the same lengths: the reader reads
the same values. ``end`` joins the side stream if no reader took the workspace (graph capture needs every fork joined).

Generation-only forwards whose metadata carries the workspace build; any other forward is unchanged.

``begin`` also runs a caller's ``side_fn(main_stream)`` on the side stream right after the build (DEP_PAD_EARLY:
``pad_mask.PadMask.begin_early``), inside the same fork and join; ``pending`` / ``join`` let a consumer of that work
join it before the reader does.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from tensorrt_llm.logger import logger

from . import main_stream as _ms

_METHOD = "msa_nvfp4_decode_workspace"


class EarlyWorkspace:
    """One model's side stream and the current forward's pending workspace build."""

    def __init__(self):
        self.stream: Optional[torch.cuda.Stream] = None
        self._metadata = None
        self._done: Optional[torch.cuda.Event] = None
        self._logged: set = set()

    def install(self, device: torch.device) -> bool:
        """Create the side stream on ``device`` (outside any capture); returns whether the lever is on."""
        if device.type != "cuda":
            return False
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=device)
        return True

    def _log_once(self, line: str) -> None:
        if line not in self._logged:
            self._logged.add(line)
            logger.info(f"[M3.1 DEP] DEP_MSA_WS_EARLY {line}")

    def begin(
        self,
        attn_metadata,
        side_fn: Optional[Callable[[torch.cuda.Stream], None]] = None,
        tokens: Optional[int] = None,
    ) -> bool:
        """Fork the workspace build for a generation-only forward whose metadata builds it, followed on the side
        stream by ``side_fn(main_stream)`` when given. Returns whether it forked (``side_fn`` ran only then).
        ``tokens``: the step's query rows (DEP_MAINST ``ws`` runs the build on the current stream at its widths)."""
        self.end()
        if self.stream is None or attn_metadata is None:
            return False
        build = getattr(attn_metadata, _METHOD, None)
        if build is None or _METHOD in attn_metadata.__dict__:
            return False
        rows = int(getattr(attn_metadata, "num_seqs", 0))
        tiles = int(getattr(attn_metadata, "msa_worst_case_max_k_tiles", 0) or 0)
        if getattr(attn_metadata, "num_contexts", 1) != 0 or rows <= 0 or tiles <= 0:
            return False
        if getattr(attn_metadata, "msa_seq_lens_cuda", None) is None:
            return False
        current = torch.cuda.current_stream()
        forked = torch.cuda.Event()
        stream = _ms.stream_for("ws", tokens, self.stream)
        forked.record(current)
        stream.wait_event(forked)
        with torch.cuda.stream(stream):
            build(rows, tiles)
            if side_fn is not None:
                side_fn(current)
        done = torch.cuda.Event()
        done.record(stream)
        self._metadata, self._done = attn_metadata, done

        def first_call(rows_: int, tiles_: int) -> torch.Tensor:
            workspace = build(rows_, tiles_)
            self._join()
            return workspace

        attn_metadata.__dict__[_METHOD] = first_call
        self._log_once(f"forked at {rows} requests ({tiles} score tiles)")
        return True

    def pending(self) -> bool:
        """Whether this forward's side-stream work is forked and not joined yet."""
        return self._done is not None

    def join(self) -> None:
        """Join the side-stream work on the current stream now (a consumer ahead of the reader)."""
        self._join()

    def _join(self) -> None:
        metadata, done = self._metadata, self._done
        self._metadata = self._done = None
        if metadata is not None:
            metadata.__dict__.pop(_METHOD, None)
        if done is not None:
            torch.cuda.current_stream().wait_event(done)

    def end(self) -> None:
        """Join a build no reader took (and drop the forward's override)."""
        if self._done is not None:
            self._log_once("joined at the end of a forward no reader took it in")
        self._join()


def engagement(on: bool) -> str:
    if not on:
        return "not installed"
    return "on: the decode reader's history scheduler on a side stream from the forward's start"
