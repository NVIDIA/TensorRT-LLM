# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CUDA graph test of the ModelCore minimax_m3_1_flash_nvfp4__sm_107__dep (rule 6: one per ModelCore).

A decode step replayed from a CUDA graph on new inputs gives the eager step's tokens and logits: the real
MiniMax-M3.1-Flash checkpoint loaded eager and with decode CUDA graphs, 8 requests, one per attention-DP rank: the
decode graph is captured for 1 request per rank, greedy generation. The method and the tolerance are in
``../_m3_graph_step.py``. Runs on 8 Rubin GPUs over two trays: no CI stage has them (registered in _NO_CI_STAGE).
"""

import pytest

from tensorrt_llm.llmapi import MoeConfig

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_graph_step import GraphStepCase, run_graph_step_test  # noqa: E402

CASE = GraphStepCase(
    model_core="minimax_m3_1_flash_nvfp4__sm_107__dep",
    checkpoint="MiniMax-M3.1-Flash",
    deployment=dict(
        tensor_parallel_size=8,
        moe_expert_parallel_size=8,
        enable_attention_dp=True,
        moe_config=MoeConfig(backend="MEGAMOE_CUTEDSL"),
    ),
    world=8,
    requests=8,
    batch=1,
    # Three loads of this checkpoint do not fit in one process (see GraphStepCase.reload_eager).
    reload_eager=False,
)


# Two or three model loads of the real checkpoint: longer than the default per-test timeout.
@pytest.mark.timeout(3600)
def test_decode_step_graph_replay_equals_eager() -> None:
    # Tolerance: max(2 x the run-to-run spread and 2 x the graph load's single-request difference, both measured in
    # this test, one bf16 ulp at the largest logit; no second eager load here); derived in _m3_graph_step.py.
    run_graph_step_test(CASE)
