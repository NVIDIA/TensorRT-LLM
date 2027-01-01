# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare the native MiniMax step prologue with the default graph scatter."""

import torch
from _torch.pyexecutor.copy_graph import capture_copy_graph, replay_copy_graph

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_copy import MsaCopySite
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.copy_plan import msa_copy_plan
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.fold_copy import FoldCopySite
from tensorrt_llm._torch.pyexecutor.device_copy import DeviceCopier, PrologueOp


def check_step_prologue(op: PrologueOp) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    native_calls = []

    def native(window: torch.Tensor, epoch: torch.Tensor | None, max_desc: int) -> None:
        native_calls.append(torch.cuda.is_current_stream_capturing())
        op(window, epoch, max_desc)

    graphs = []
    for prologue in (None, native):
        plan = msa_copy_plan(
            parallel_scatter=True,
            in_graph=True,
            early_copy=True,
            step_epoch=True,
            prologue_op=prologue,
            cpp_scatter=prologue is not None,
        )
        graphs.append(capture_copy_graph(DeviceCopier(plan, device)))
    assert native_calls == [False, True]  # Warmup and capture.
    sites = (FoldCopySite.SLOTS, FoldCopySite.CONTROL, MsaCopySite.DEVICE_CACHE_SLOTS)
    for step in range(6):
        va = [step * 100 + i for i in range(16)]
        vb = [step * 1000 - i for i in range(16)]
        expected_a = [-1, -2, -3, -4] + va[4:] if step == 2 else va
        expected = [-17] * 48 if step == 3 else expected_a + vb + expected_a
        for copier, graph, dsts, out in graphs:
            replay_copy_graph(
                copier,
                graph,
                dsts,
                (va, vb),
                sites,
                overlap=step == 2,
                flush=step != 3,
                discard_sentinel=-17,
            )
            assert out.tolist() == expected, step
            assert copier.epoch is not None
            assert int(copier.epoch.item()) == step + 2, step
