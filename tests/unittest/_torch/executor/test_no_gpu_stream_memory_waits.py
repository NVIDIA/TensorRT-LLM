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
"""Static guard: no CUDA stream memory operation anywhere in the PyTorch executor package.

An unsatisfied stream memory wait (cuStreamWaitValue*) with kernels queued behind it can stop other streams
of the process until the value is written; a wait whose value only later CUDA work of the same GPU writes may then
never end. That hung the in-pass landing gate's first version and is measured by
kv_cache_manager_v2_tests/test_stream_memory_wait_hazard.py. The executor's waits are host waits and stream waits on
recorded events (connectors/landing_gate.py). Any use of the family below -- the waits, the writes that would advance
them, the batch op, their flags -- fails this test, comments included, so it cannot come back unnoticed.
"""

import os
import re

import tensorrt_llm._torch.pyexecutor as pyexecutor

FORBIDDEN = re.compile(
    r"cuStreamWaitValue|cuStreamWriteValue|cuStreamBatchMemOp|CU_STREAM_WAIT_VALUE|"
    r"CU_STREAM_WRITE_VALUE|cudaStreamWaitValue|cudaStreamWriteValue"
)


def test_the_executor_package_uses_no_stream_memory_operation():
    root = os.path.dirname(os.path.abspath(pyexecutor.__file__))
    hits = []
    scanned = 0
    for directory, _, names in os.walk(root):
        for name in names:
            if not name.endswith(".py"):
                continue
            path = os.path.join(directory, name)
            scanned += 1
            with open(path, encoding="utf-8", errors="replace") as f:
                for number, line in enumerate(f, 1):
                    if FORBIDDEN.search(line):
                        hits.append(f"{os.path.relpath(path, root)}:{number}: {line.strip()[:120]}")
    assert scanned > 50, f"scanned only {scanned} files under {root}"
    assert not hits, "stream memory operations under tensorrt_llm/_torch/pyexecutor:\n" + "\n".join(
        hits
    )
