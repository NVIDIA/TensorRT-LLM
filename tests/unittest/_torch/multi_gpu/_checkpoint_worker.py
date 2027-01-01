# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker-side checks for the resident TP1 checkpoint test."""

from tensorrt_llm.executor.worker import GenerationExecutorWorker


class PaddingCheckpointWorker(GenerationExecutorWorker):
    """Check the warmed worker before the controller prepares capture."""

    def checkpoint_profile(self) -> dict:
        """Verify that warmup retained a padding request and its native KV cache.

        Returns:
            The unmodified checkpoint profile from the worker.

        Raises:
            AssertionError: If the runner or the manager lost the padding owner.
        """
        checkpoint = self._require_native_checkpoint()
        engine = checkpoint.engine
        runner = checkpoint._resident_decoder().cuda_graph_runner
        manager = engine.kv_cache_manager
        padding_ids = runner.retiring_padding_ids(engine.resource_manager, manager)
        assert padding_ids, "Warmup did not retain a graph padding request"
        assert padding_ids <= manager.kv_cache_map.keys(), "Missing padding KV owner"
        return super().checkpoint_profile()
