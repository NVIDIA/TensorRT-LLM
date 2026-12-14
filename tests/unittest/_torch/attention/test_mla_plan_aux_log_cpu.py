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
"""CPU tests of the step-start MLA plan launch: the stream each plan is sized and run on, the FP8
plan guards, and the once-per-process INFO line.

``mla_plan_aux.py`` is loaded on its own, with the CUDA stream / event calls, the plan functions
and the TRT-LLM logger replaced by stand-ins, so no GPU and no ``tensorrt_llm`` import is
needed. Run with ``python -m unittest`` or pytest.
"""

import contextlib
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

SRC = Path(__file__).resolve().parents[4] / "tensorrt_llm/_torch/attention_backend/mla_plan_aux.py"
PKG = "k3_mla_plan_aux_log_test"
ENV = "TRTLLM_K3_MLA_PLAN_AUX"
PREFIX = "K3 MLA plan aux: first step-start plan launch in this process "


def _package(name):
    pkg = types.ModuleType(name)
    pkg.__path__ = []
    return pkg


def _metadata(num_gen=4, q_len=4, num_contexts=0, fp4=True, fp8=True):
    return SimpleNamespace(
        num_contexts=num_contexts,
        num_generations=num_gen,
        beam_width=1,
        num_tokens=num_gen * q_len,
        num_ctx_tokens=0,
        kv_lens_cuda_runtime=torch.arange(1000, 1000 + num_gen, dtype=torch.int32),
        kv_cache_manager=object(),
        _fp4_mla_device_page_table=True,
        _fp4_mla_packed_plan=torch.zeros(8, dtype=torch.int32) if fp4 else None,
        _cute_dsl_mla_split_plan=torch.zeros(8, dtype=torch.int32) if fp8 else None,
    )


class _Logger:
    """Stand-in for the TRT-LLM logger: keeps every message with its severity."""

    def __init__(self):
        self.messages = []

    def __getattr__(self, severity):
        return lambda *msg, **kwargs: self.messages.append((severity, " ".join(map(str, msg))))


class _Stream:
    def __init__(self, device=None):
        pass

    def wait_event(self, event):
        pass


class _Event:
    def record(self, stream=None):
        pass


class PlanAuxLaunchLogTest(unittest.TestCase):
    def setUp(self):
        self.logger = _Logger()
        self.plans = []
        self.events = []  # (stand-in, the stream it ran on), in call order
        self.where = "main"
        self.geometry = object()
        self.capturing = False
        logger_module = types.ModuleType("tensorrt_llm.logger")
        logger_module.logger = self.logger
        fp4_mla = types.ModuleType(f"{PKG}.fp4_mla")

        def step_plan_geometry(*args, **kwargs):
            self.events.append(("fp4_geometry", self.where))
            return self.geometry

        def generation_step_metadata(metadata, num_tokens, num_gen, plan_geometry):
            self.assertIs(plan_geometry, self.geometry)
            self.events.append(("fp4", self.where))
            self.plans.append("fp4")

        def split_kv_plan(*args):
            self.events.append(("fp8", self.where))
            self.plans.append("fp8")

        fp4_mla._fp4_mla_step_plan_geometry = step_plan_geometry
        fp4_mla._fp4_mla_generation_step_metadata = generation_step_metadata
        cute_dsl_mla = types.ModuleType(f"{PKG}.fmha.cute_dsl_mla")
        cute_dsl_mla._SPLIT_PLAN_MAX_REQUESTS = 1024
        cute_dsl_mla.CuteDslMlaFmha = type(
            "CuteDslMlaFmha", (), {"_split_kv_plan": staticmethod(split_kv_plan)}
        )
        stubs = {
            "tensorrt_llm": _package("tensorrt_llm"),
            "tensorrt_llm.logger": logger_module,
            PKG: _package(PKG),
            f"{PKG}.fp4_mla": fp4_mla,
            f"{PKG}.fmha": _package(f"{PKG}.fmha"),
            f"{PKG}.fmha.cute_dsl_mla": cute_dsl_mla,
        }
        main = _Stream()
        for patcher in (
            mock.patch.dict(sys.modules, stubs),
            mock.patch.object(torch.cuda, "current_stream", lambda device=None: main),
            mock.patch.object(torch.cuda, "current_device", lambda: 0),
            mock.patch.object(torch.cuda, "Stream", _Stream),
            mock.patch.object(torch.cuda, "Event", _Event),
            mock.patch.object(torch.cuda, "stream", self.on_stream),
            mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: self.capturing),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    @contextlib.contextmanager
    def on_stream(self, stream):
        """Stand-in for ``torch.cuda.stream``: the stand-ins called inside run on the aux stream."""
        self.where = "aux"
        try:
            yield
        finally:
            self.where = "main"

    def load(self, env_value):
        """The module imported with the gate set to ``env_value`` (None: unset)."""
        with mock.patch.dict(os.environ):
            os.environ.pop(ENV, None)
            if env_value is not None:
                os.environ[ENV] = env_value
            spec = importlib.util.spec_from_file_location(f"{PKG}.mla_plan_aux", SRC)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        return module

    def lines(self):
        return [(sev, msg) for sev, msg in self.logger.messages if msg.startswith(PREFIX)]

    def test_logged_once_with_the_gate_on(self):
        mpa = self.load("1")
        self.assertEqual(self.logger.messages, [])  # the import alone logs nothing
        attn = SimpleNamespace(num_heads=96)
        for _ in range(3):
            md = _metadata()
            self.assertTrue(mpa.launch_step_mla_plans(md, attn, attn))
            mpa.wait_step_mla_plans(md)
        self.assertEqual(self.plans, ["fp4", "fp8"] * 3)
        expected = f"({ENV}=1; plans: fp4_packed=1 fp8_split_kv=1; graph_capture=0)"
        self.assertEqual(self.lines(), [("info", PREFIX + expected)])

    def test_never_logged_with_the_gate_off(self):
        for env_value in (None, "0"):
            with self.subTest(gate=env_value):
                mpa = self.load(env_value)
                attn = SimpleNamespace(num_heads=96)
                for _ in range(3):
                    md = _metadata()
                    self.assertFalse(mpa.launch_step_mla_plans(md, attn, attn))
                    mpa.wait_step_mla_plans(md)
                self.assertEqual(self.plans, [])
                self.assertEqual(self.logger.messages, [])

    def test_logged_at_the_first_launch_that_returns_true(self):
        mpa = self.load("1")
        attn = SimpleNamespace(num_heads=96)
        # A mixed batch and a step with nothing to plan launch nothing and log nothing.
        self.assertFalse(mpa.launch_step_mla_plans(_metadata(num_contexts=1), attn, attn))
        self.assertFalse(mpa.launch_step_mla_plans(_metadata(), None, None))
        self.assertFalse(mpa.launch_step_mla_plans(_metadata(fp4=False, fp8=False), attn, attn))
        self.assertEqual(self.logger.messages, [])
        # The first launch (FP8 plan only, under a graph capture) logs; the refused second fork
        # of that step and the later launches do not.
        self.capturing = True
        md = _metadata()
        self.assertTrue(mpa.launch_step_mla_plans(md, None, attn))
        self.assertFalse(mpa.launch_step_mla_plans(md, attn, attn))
        mpa.join_step_mla_plans(md)
        self.capturing = False
        self.assertTrue(mpa.launch_step_mla_plans(_metadata(), attn, attn))
        self.assertEqual(self.plans, ["fp8", "fp4", "fp8"])
        expected = f"({ENV}=1; plans: fp4_packed=0 fp8_split_kv=1; graph_capture=1)"
        self.assertEqual(self.lines(), [("info", PREFIX + expected)])

    def test_the_fp4_plan_is_sized_on_the_main_stream_before_the_fork(self):
        mpa = self.load("1")
        attn = SimpleNamespace(num_heads=96)
        self.assertTrue(mpa.launch_step_mla_plans(_metadata(), attn, attn))
        # The geometry (which grows the plan buffer when a step needs a larger one) runs on the
        # main stream before the fork; the plans run on the aux stream, with that geometry.
        self.assertEqual(self.events, [("fp4_geometry", "main"), ("fp4", "aux"), ("fp8", "aux")])

    def test_the_fp8_plan_stays_on_the_consumer_when_its_buffer_is_too_small(self):
        mpa = self.load("1")
        attn = SimpleNamespace(num_heads=96)
        md = _metadata(num_gen=4)
        # Fewer slots than this step has requests: the consumer (on the main stream) grows the
        # buffer, so the aux launch leaves the FP8 plan out.
        md._cute_dsl_mla_split_plan = torch.zeros(3, dtype=torch.int32)
        self.assertFalse(mpa.launch_step_mla_plans(md, None, attn))
        self.assertTrue(mpa.launch_step_mla_plans(md, attn, attn))
        mpa.wait_step_mla_plans(md)
        self.assertEqual(self.plans, ["fp4"])
        expected = f"({ENV}=1; plans: fp4_packed=1 fp8_split_kv=0; graph_capture=0)"
        self.assertEqual(self.lines(), [("info", PREFIX + expected)])

    def test_the_fp8_plan_is_not_launched_beyond_its_request_limit(self):
        mpa = self.load("1")
        attn = SimpleNamespace(num_heads=96)
        # The split-KV plan covers at most 1024 requests (beyond, the consumer plans nothing).
        md = _metadata(num_gen=1025, q_len=1)
        md._cute_dsl_mla_split_plan = torch.zeros(2048, dtype=torch.int32)
        self.assertFalse(mpa.launch_step_mla_plans(md, None, attn))
        md = _metadata(num_gen=1024, q_len=1)
        md._cute_dsl_mla_split_plan = torch.zeros(2048, dtype=torch.int32)
        self.assertTrue(mpa.launch_step_mla_plans(md, None, attn))
        self.assertEqual(self.plans, ["fp8"])


if __name__ == "__main__":
    unittest.main()
