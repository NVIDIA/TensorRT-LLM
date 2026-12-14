# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the Small-BH KDA fence switches.

``TRTLLM_K3_KDA_SMALLBH_ASYNC_FENCE`` and ``TRTLLM_K3_KDA_SMALLBH_O_STORE_WAIT`` are read and
validated once, when the Small-BH module is imported, and the K1 / K2 launches pass those values to
their compile caches; with either one on, the first launch logs one INFO line. The module is loaded
from its source file (no GPU, no compiled extension); the compile functions are replaced by
recorders, so no kernel is built.
"""

import importlib.util
import itertools
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import pytest
import torch

pytest.importorskip("cutlass")

REPO = Path(__file__).resolve().parents[5]
SMALL_BH = (
    REPO / "tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/kda_chunked_bt16_small_bh.py"
)
FENCE = "TRTLLM_K3_KDA_SMALLBH_ASYNC_FENCE"
WAIT = "TRTLLM_K3_KDA_SMALLBH_O_STORE_WAIT"
_IDS = itertools.count()


def load_small_bh(fence, wait):
    """A fresh copy of the Small-BH module, imported with the two switches set (None = unset)."""
    with mock.patch.dict(os.environ):
        for name, value in ((FENCE, fence), (WAIT, wait)):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        spec = importlib.util.spec_from_file_location(f"_k3_small_bh_switch_{next(_IDS)}", SMALL_BH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def launch(module, pairs=1, k1=True):
    """``pairs`` K1 + K2 launches of ``module``.

    The compile functions are recorders, so no kernel is built, and ``tensorrt_llm.logger`` is a
    stand-in that keeps the INFO lines. With ``k1=False`` only K2 is launched from ``module``; its
    inputs come from the K1 of a copy with both switches off. Returns ``seen`` (the compile
    arguments per kernel), ``lines`` (the INFO lines) and ``events`` (compiles and lines in order).
    """
    seen, lines, events = {}, [], []

    def recorder(kernel):
        def compile_kernel(*args):
            seen[kernel] = args
            events.append(kernel)
            return lambda *launch_args: None

        return compile_kernel

    def info(line):
        lines.append(line)
        events.append(line)

    b, t, h, d = 1, 32, 2, 128
    q = torch.zeros(b, t, h, d, dtype=torch.bfloat16)
    beta = torch.zeros(b, t, h, dtype=torch.bfloat16)
    source = module if k1 else load_small_bh(None, None)
    logger_module = types.ModuleType("tensorrt_llm.logger")
    logger_module.logger = types.SimpleNamespace(info=info)
    with (
        mock.patch.dict(sys.modules, {"tensorrt_llm.logger": logger_module}),
        mock.patch.object(source, "_compile_k1", recorder("k1")),
        mock.patch.object(module, "_compile_k2", recorder("k2")),
    ):
        for _ in range(pairs):
            qd, kd, kr, mqk, mkk, gk = source.chunk_kda_fwd_k1(
                q, q, q, beta, torch.zeros(h * d), torch.zeros(h)
            )
            module.chunk_kda_fwd_k2(qd, kd, kr, q, mqk, mkk, gk)
    return types.SimpleNamespace(seen=seen, lines=lines, events=events)


def launched_flags(module):
    """The fence flags that one K1 and one K2 launch pass to their compile caches."""
    seen = launch(module).seen
    return seen["k1"][-1], seen["k2"][-2:]


def engaged_line(fence, wait):
    return (
        f"K3 KDA Small-BH fence path engaged ({FENCE}={fence}, {WAIT}={wait}): "
        "first Small-BH K1 / K2 launch in this process"
    )


class SmallBhSwitchTest(unittest.TestCase):
    def test_default_off(self):
        module = load_small_bh(None, None)
        self.assertIs(module.ASYNC_FENCE, False)
        self.assertIs(module.O_STORE_WAIT, False)
        self.assertEqual(launched_flags(module), (False, (False, False)))

    def test_each_switch_alone(self):
        fence = load_small_bh("1", "0")
        self.assertEqual(launched_flags(fence), (True, (True, False)))
        wait = load_small_bh(None, "1")
        self.assertEqual(launched_flags(wait), (False, (False, True)))

    def test_values_other_than_0_or_1_raise_at_import(self):
        for fence, wait, name in (
            ("2", None, FENCE),
            ("true", "0", FENCE),
            ("", "0", FENCE),
            (None, "on", WAIT),
            ("0", " 1", WAIT),
        ):
            with self.subTest(fence=fence, wait=wait):
                with self.assertRaisesRegex(ValueError, f"^{name} must be 0 or 1"):
                    load_small_bh(fence, wait)

    def test_launches_use_the_values_read_at_import(self):
        module = load_small_bh("1", "1")
        with mock.patch.dict(os.environ, {FENCE: "0", WAIT: "x"}):
            self.assertEqual(launched_flags(module), (True, (True, True)))
        module = load_small_bh("0", "0")
        with mock.patch.dict(os.environ, {FENCE: "1", WAIT: "1"}):
            self.assertEqual(launched_flags(module), (False, (False, False)))

    def test_one_info_line_per_process_with_a_switch_on(self):
        """The first K1 / K2 launch logs both values once; later launches add nothing."""
        for fence, wait in (("1", "0"), ("0", "1"), ("1", "1"), ("1", None)):
            with self.subTest(fence=fence, wait=wait):
                line = engaged_line(fence, wait or "0")
                run = launch(load_small_bh(fence, wait), pairs=3)
                self.assertEqual(run.lines, [line])
                self.assertEqual(run.events[:3], [line, "k1", "k2"])  # before the first compile
                # A K2 launch with no K1 launch of this module before it logs the line as well.
                run = launch(load_small_bh(fence, wait), pairs=2, k1=False)
                self.assertEqual(run.lines, [line])
                self.assertEqual(run.events[:3], ["k1", line, "k2"])

    def test_no_info_line_with_both_switches_off(self):
        for fence, wait in ((None, None), ("0", "0"), ("0", None)):
            with self.subTest(fence=fence, wait=wait):
                self.assertEqual(launch(load_small_bh(fence, wait), pairs=2).lines, [])


if __name__ == "__main__":
    unittest.main()
