# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-forward draft hidden projection. Experimental helper only; no target dispatch is installed."""


class HiddenAhead:
    """Call prepare before token selection, consume at the original hidden/embedding join on the main stream."""

    def __init__(self, worker_stream, project):
        self.stream = worker_stream  # dedicated to this forward, or externally serialized
        self.project = project
        self.pending = None
        self.step = 0

    def prepare(self, hidden):
        import torch

        if self.pending is not None or self.step >= 3:
            raise ValueError("a draft projection is already pending or the forward is complete")
        if (
            tuple(hidden.shape) != ((4 if self.step == 0 else 1), 8192)
            or not hidden.is_cuda
            or hidden.dtype != torch.bfloat16
            or self.stream.device != hidden.device
        ):
            raise ValueError("unsupported hidden state")
        self.stream.wait_stream(torch.cuda.current_stream(hidden.device))
        with torch.cuda.stream(self.stream):
            hidden.record_stream(self.stream)
            projected = self.project(
                hidden
            )  # original norm and hidden projection, without embedding
        self.pending = (hidden, projected)

    def consume(self, hidden):
        import torch

        if self.pending is None or self.pending[0] is not hidden:
            raise ValueError("wrong or stale hidden producer")
        main = torch.cuda.current_stream(hidden.device)
        main.wait_stream(self.stream)
        _, projected = self.pending
        projected.record_stream(main)
        self.pending = None
        self.step += 1
        return projected
