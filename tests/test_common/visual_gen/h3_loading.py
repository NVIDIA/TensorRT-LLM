# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from test_common.llm_data import get_checkpoint

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen.args import VisualGenArgs
    from tensorrt_llm.visual_gen.visual_gen import VisualGen


def minimax_h3_checkpoint_path() -> str:
    override = os.environ.get("MINIMAX_H3_CHECKPOINT")
    if override and not Path(override).is_dir():
        raise FileNotFoundError(override)
    return override or get_checkpoint("MiniMax-H3")


def _record_worker_pipeline(
    directory: Path, ce_marker_dir: Path | None = None, **worker_args: Any
) -> None:
    import torch.distributed as dist

    from tensorrt_llm._torch.visual_gen import executor
    from tensorrt_llm.visual_gen.visual_gen import run_diffusion_worker

    generation_ready = False

    class RecordingLoader(executor.PipelineLoader):
        def load(self, *args, **kwargs):
            nonlocal generation_ready
            pipeline = super().load(*args, **kwargs)
            target = type(pipeline)
            (directory / str(dist.get_rank())).write_text(
                f"{target.__module__}.{target.__qualname__}"
            )
            generation_ready = True
            return pipeline

    if ce_marker_dir is not None:
        from tensorrt_llm._torch.visual_gen.ulysses_ce_context import HeadChunkedUlysses

        original_finish = HeadChunkedUlysses.finish
        observed = False

        def record_finish(exchange: HeadChunkedUlysses, *, capturing: bool) -> None:
            nonlocal observed
            original_finish(exchange, capturing=capturing)
            if generation_ready and not observed:
                (ce_marker_dir / str(dist.get_rank())).write_text("complete")
                observed = True

        finish_patch = patch.object(HeadChunkedUlysses, "finish", record_finish)
    else:
        finish_patch = nullcontext()

    with patch.object(executor, "PipelineLoader", RecordingLoader), finish_patch:
        run_diffusion_worker(**worker_args)


def load_default_h3_visual_gen(
    args: VisualGenArgs, *, ce_marker_dir: Path | None = None
) -> VisualGen:
    """Start the public executor and check the pipeline instance loaded by every rank."""
    from tensorrt_llm import VisualGen
    from tensorrt_llm._torch.visual_gen import executor
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
        MiniMaxH3Pipeline,
    )

    expected = f"{MiniMaxH3Pipeline.__module__}.{MiniMaxH3Pipeline.__qualname__}"
    if ce_marker_dir is not None:
        ce_marker_dir.mkdir()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        worker = partial(_record_worker_pipeline, directory, ce_marker_dir=ce_marker_dir)
        with patch.object(executor, "run_diffusion_worker", worker):
            engine = VisualGen(model=args.model, args=args)
        targets = {int(path.name): path.read_text() for path in directory.iterdir()}
        if targets != dict.fromkeys(range(args.parallel_config.n_workers), expected):
            engine.shutdown()
            pytest.fail(
                f"Expected {expected} on every H3 worker, loaded targets by rank: {targets}"
            )
    return engine
