# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare a private copy of the in-tree MXFP4 sampler and recovery kernels."""

import re
import shutil
from pathlib import Path

_SUM = re.compile(r"\b(?P<a>\w+)\[0\]\s*\+\s*(?P=a)\[1\]\s*\+\s*(?P=a)\[2\]\s*\+\s*(?P=a)\[3\]")
_TREE = r"(\g<a>[0] + \g<a>[2]) + (\g<a>[1] + \g<a>[3])"
_SITES = {
    "sampler_upper_fp4.py": 2,
    "sampler_upper_glmflash_fp4.py": 2,
    "fp4_safe_filter.py": 6,
    "fp4_glm_fulltile_filter.py": 16,
    "fp4_queue_recovery.py": 2,
    "fp4_glmflash_queue_recovery.py": 2,
    "native_heads.py": 1,
}
_PAIR_OLD = """    result=cute.make_tensor(acc.iterator,cute.make_layout(2)).load()
    for chain in cutlass.range_constexpr(1,4):
        other=cute.make_tensor(acc.iterator+chain*2,cute.make_layout(2)).load()
        result=indexer_add_packed_f32x2(result,other,rnd="rn")
"""
_PAIR_NEW = """    s0 = cute.make_tensor(acc.iterator, cute.make_layout(2)).load()
    s1 = cute.make_tensor(acc.iterator + 2, cute.make_layout(2)).load()
    s2 = cute.make_tensor(acc.iterator + 4, cute.make_layout(2)).load()
    s3 = cute.make_tensor(acc.iterator + 6, cute.make_layout(2)).load()
    even = indexer_add_packed_f32x2(s0, s2, rnd="rn")
    odd = indexer_add_packed_f32x2(s1, s3, rnd="rn")
    result = indexer_add_packed_f32x2(even, odd, rnd="rn")
"""


def prepare(source: Path, target: Path) -> None:
    """Match the four FP32 chains in DeepGEMM without changing the default kernels."""
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, expected in _SITES.items():
        path = target / "prefill" / name
        code, count = _SUM.subn(_TREE, path.read_text())
        if count != expected:
            raise ValueError(f"Expected {expected} head reductions in {name}, found {count}")
        if name == "fp4_safe_filter.py":
            if code.count(_PAIR_OLD) != 1:
                raise ValueError("Expected one paired FP32 reduction in the short filter")
            code = code.replace(_PAIR_OLD, _PAIR_NEW)
        code = code.replace("left-associated sum", "even/odd reduction")
        code = code.replace("Preserve left-to-right accumulation.", "Pair even and odd chains.")
        compile(code, str(path), "exec")
        path.write_text("# Modified by NVIDIA in 2026 to pair even and odd FP32 chains.\n" + code)

    # The private plan uses the caller's stream-local workspace for all five allocations.
    path = target / "prefill" / "api.py"
    code = path.read_text()
    before = "return torch.empty(shape, device=q.device, dtype=dtype)"
    if code.count(before) != 1:
        raise ValueError("The prefill workspace allocator has changed")
    code = code.replace(before, 'return policy["buffers"](shape, dtype)')
    compile(code, str(path), "exec")
    path.write_text("# Modified by NVIDIA in 2026 to reuse a prefill workspace.\n" + code)
