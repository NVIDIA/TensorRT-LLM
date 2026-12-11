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
"""TRTLLM_GEN_XQA_DECODE_SM_SCALE: full-attention decode KV splits of the trtllm-gen XQA path.

The knob is read once per process by the C++ attention op, so every arm runs in its own
subprocess on the same seeded inputs: a decode batch whose ``batch x kv_heads`` exceeds the SM
count (one KV split per sequence without the knob) and one context much longer than the rest.
Every split arm must match the knob-off output within the multi-CTA reduction tolerance and log
that it split; ``1`` is the knob-off path bit for bit.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_HERE = Path(__file__).resolve().parent
_SPLIT_LOG = "trtllm-gen decode KV split"

# A rank of an attention-DP generation server keeps every KV head of the layer.
_NUM_HEADS = 128
_NUM_KV_HEADS = 16
_HEAD_DIM = 64
_QUERY_ROWS = 8  # target + draft tokens of one request
_PAGE_SIZE = 32


def _case_dict():
    cached = [24576] + [1536] * 18
    return dict(
        num_heads=_NUM_HEADS,
        num_kv_heads=_NUM_KV_HEADS,
        head_dim=_HEAD_DIM,
        seq_lens=[_QUERY_ROWS] * len(cached),
        num_cached_tokens=cached,
        num_contexts=0,
        dtype="bfloat16",
        kv_dtype="fp8",
        page_size=_PAGE_SIZE,
        kv_layout="HND",
    )


def _worker(case_json: str, out_path: str) -> None:
    sys.path.insert(0, str(_HERE))
    from backend_case import BackendCase, generate_inputs, run_backend

    case = BackendCase.from_dict(json.loads(case_json))
    inputs = generate_inputs(case, seed=1234)
    out = run_backend(
        case,
        "TRTLLM",
        inputs,
        kv_dtype=torch.float8_e4m3fn,
        cuda_graph=True,
        kv_layout="HND",
    )
    torch.save(out.float().cpu(), out_path)


def _run_arm(tmp_path: Path, name: str, sm_scale) -> tuple:
    out_path = tmp_path / f"{name}.pt"
    env = dict(os.environ)
    env.pop("TRTLLM_GEN_XQA_DECODE_SM_SCALE", None)
    if sm_scale is not None:
        env["TRTLLM_GEN_XQA_DECODE_SM_SCALE"] = sm_scale
    env["TLLM_LOG_LEVEL"] = "INFO"
    env["PYTHONPATH"] = os.pathsep.join([str(_HERE), env.get("PYTHONPATH", "")])
    proc = subprocess.run(
        [sys.executable, __file__, json.dumps(_case_dict()), str(out_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return torch.load(out_path), proc.stdout + proc.stderr


def _requires_trtllm_gen() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    major, minor = torch.cuda.get_device_capability()
    if major * 10 + minor not in (100, 103, 107):
        pytest.skip("trtllm-gen XQA decode runs on SM100 / SM103 / SM107")
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    if 19 * _NUM_KV_HEADS < sm_count:
        pytest.skip("the batch must give every sequence a single KV split without the knob")


def _assert_close(ref: torch.Tensor, out: torch.Tensor) -> None:
    assert out.shape == ref.shape
    assert torch.isfinite(out).all()
    max_abs = (out - ref).abs().max().item()
    cosine = torch.nn.functional.cosine_similarity(
        out.flatten().double(), ref.flatten().double(), dim=0
    ).item()
    assert max_abs <= 2e-2, max_abs
    assert cosine >= 0.9999, cosine


def test_full_attention_decode_splits_match_one_split(tmp_path):
    _requires_trtllm_gen()
    ref, ref_log = _run_arm(tmp_path, "off", None)
    assert _SPLIT_LOG not in ref_log
    for name, sm_scale in (("k4", "4"), ("k8", "8"), ("auto", "auto")):
        out, log = _run_arm(tmp_path, name, sm_scale)
        assert _SPLIT_LOG in log, name
        _assert_close(ref, out)


def test_explicit_one_is_off(tmp_path):
    _requires_trtllm_gen()
    ref, _ = _run_arm(tmp_path, "off", None)
    out, log = _run_arm(tmp_path, "one", "1")
    assert _SPLIT_LOG not in log
    assert torch.equal(ref, out)


if __name__ == "__main__":
    _worker(sys.argv[1], sys.argv[2])
