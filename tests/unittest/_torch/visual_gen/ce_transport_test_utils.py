# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Shared host-agreement checks for copy-engine transport ownership."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransport


def _exercise_transport_recovery(rank: int, control_group: dist.ProcessGroup) -> None:
    # Run the transport's host preflight with simulated GPU work and real Gloo agreement.
    for outcome in ("recover", "disabled", "epoch", "launch", "unmatched"):
        transport = CeTransport.__new__(CeTransport)
        transport.pool = SimpleNamespace(world_size=2, rank=rank, group=object())
        transport._expected = None
        transport._enabled = outcome != "disabled" or rank == 0
        transport._completed = int(outcome == "epoch" and rank == 1)
        transport._unfinished = True
        transport._can_drain = True
        transport._launch_pending = outcome == "launch" and rank == 1
        transport._sent = set()
        transport._received = {(1, 0)} if outcome == "unmatched" and rank == 0 else set()
        finished = []
        with (
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(transport, "_finish", lambda: finished.append(True)),
        ):
            if outcome == "unmatched":
                with pytest.raises(RuntimeError, match="lacks a matching signal"):
                    transport.recover(control_group=control_group)
            else:
                assert transport.recover(control_group=control_group) == (outcome == "recover")
        assert bool(finished) == (outcome == "recover")
