# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native CSA2 dispatch for SM103 split-row logits."""

from contextlib import nullcontext

import torch

from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.fp4_paged_mqa_logits import (
    FP4_MQA_TACTICS,
)
from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
    autotune,
)
from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
    CuteDSLFP4PagedMQALogitsRunner,
    fp4_mqa_num_sms,
)
from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

from .sm103_support import is_sm103_device


class Fp4PagedMqaLogitsRunner(TunableRunner):
    """Score packed FP4 query rows with an SM103 FP32 schedule.

    Inputs in order are Q [B, R, H, 64], scales [B, R, H], KV [pages, 64, 1, 68],
    weights [B * R, H], request lengths [B], page table [B, pages per request]
    and schedule [SM count + 1, 2]. For block selection append output maxima
    [B * N, aligned width / 32] and visibility limits [B * N], where N = R * H / 32.
    """

    primes_cached_tactics = True
    tuning_config = TuningConfig(use_cuda_graph=True)
    op = "csa2::fp4_paged_mqa_logits"

    def __init__(self, q: torch.Tensor, width: int) -> None:
        """Use packed query geometry from q. Width is the output capacity, independent of live lengths."""
        self.width = width
        self.geometry = (q.shape[2], q.shape[1])
        self.configs = FP4_MQA_TACTICS.get(self.geometry, ())
        self.sms = fp4_mqa_num_sms(q.device)

    def unique_id(self) -> tuple:
        return self.geometry, self.sms, TRTLLM_ENABLE_PDL

    def tactic_name(self, tactic: int) -> str:
        return str(self.configs[tactic])

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[int]:
        q = inputs[0]
        if not is_sm103_device(q.device):
            return []
        return [i for i, t in enumerate(self.configs) if t.supports_batch(q.shape[0])]

    def forward(self, inputs: list[torch.Tensor], *, tactic: int = -1, **kwargs) -> torch.Tensor:
        valid = self.get_valid_tactics(inputs, None)
        if not valid:
            raise ValueError(
                f"CSA2 FP4 needs SM103 enabled and a supported geometry, got {inputs[0].device} {self.geometry}"
            )
        if tactic == -1:
            tactic = {(32, 3): 1, (64, 1): 2}.get(self.geometry, 0)
        return CuteDSLFP4PagedMQALogitsRunner.forward(
            *inputs[:7],
            self.width,
            row_heads=32,
            block_max32_out=inputs[7] if len(inputs) == 9 else None,
            row_visible=inputs[8] if len(inputs) == 9 else None,
            tactic=self.configs[tactic if tactic in valid else 0],
        )

    def run(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        """Use the warmed winner during capture without profiling or priming kernels."""
        with torch.cuda.device(inputs[0].device):
            tuner = AutoTuner.get()
            capture = tuner.is_tuning_mode and torch.cuda.is_current_stream_capturing()
            with autotune(False) if capture else nullcontext():
                _, tactic = tuner.choose_one(self.op, [self], self.tuning_config, inputs)
            return self.forward(inputs, tactic=tactic)
