# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the verdict caches of ``kimi_kda/_kda_trusted_launch.py``.

The CuTe modules are replaced by recorders and the operands are CPU tensors that report
``is_cuda``, so the launch functions run up to the stand-in launch. The cached verdicts (the
convolution's layout verdict, the recurrence's constant verdict) must be recomputed when the
weight, the conv pool or ``a_log`` / ``dt_bias`` keep their Python object but change their
storage or alignment (a weight reload or a ``.data`` swap).
"""

import contextlib
import importlib.util
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "tensorrt_llm" / "_torch" / "modules" / "kimi_kda" / "_kda_trusted_launch.py"

HEADS = 2
CHANNELS = HEADS * 384


class _CudaLike(torch.Tensor):
    """A CPU tensor that reports ``is_cuda``."""

    @property
    def is_cuda(self):
        return True


def _cuda_like(t):
    return t.as_subclass(_CudaLike)


def _load():
    spec = importlib.util.spec_from_file_location("kda_trusted_launch_under_test", SOURCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _misaligned(shape, dtype, elements=1):
    """A tensor of ``shape`` whose data pointer is not 16-byte aligned (a view into a buffer)."""
    count = 1
    for n in shape:
        count *= n
    base = torch.zeros(count + 16, dtype=dtype)
    view = base[elements : elements + count].view(shape)
    assert view.data_ptr() % 16
    return view


class _Fpc:
    """Stand-in of ``fused_prefill_conv``: the compile step counts, the kernel logs."""

    MAX_GRID_YZ = 65535
    FORCE_L = FORCE_W = 1
    cuda = types.SimpleNamespace(CUstream=lambda ptr: ptr)

    def __init__(self):
        self.compiles = 0
        self.launches = 0

    def _grid_runs(self, *args):
        return 1

    def _specialization(self, *args):
        return (), None

    def _conv_layouts(self, *args):
        return ()

    def compile_prefill_conv(self, device, layouts):
        self.compiles += 1

        def kernel(*args):
            self.launches += 1

        return kernel


class _Sbh:
    def __init__(self):
        self.launches = 0

    def chunk_kda_fwd(self, *args, **kwargs):
        self.launches += 1


class TrustedLaunchVerdictTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()
        self.fpc, self.sbh = _Fpc(), _Sbh()
        self.mod._MODULES["mods"] = (self.fpc, self.sbh, object())
        self.mod._DEVICE_INFO[torch.device("cpu")] = (True, 148)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(torch.cuda, "device", contextlib.nullcontext))
        stack.enter_context(
            mock.patch.object(
                torch.cuda, "current_stream", lambda device: types.SimpleNamespace(cuda_stream=0)
            )
        )

    def plan(self, n=1):
        return types.SimpleNamespace(
            conv_ok=True,
            fi_ok=True,
            device=torch.device("cpu"),
            slot_indices=torch.zeros(n, dtype=torch.int32),
            cu_seqlens_conv=torch.zeros(n + 1, dtype=torch.int32),
            cu_seqlens=torch.zeros(n + 1, dtype=torch.int32),
            has_init_rows=torch.zeros(n, dtype=torch.bool),
            conv_ptrs=frozenset(),
            fi_ptrs=frozenset(),
        )

    # ---- convolution ----
    def conv_operands(self):
        src = _cuda_like(torch.zeros(8, CHANNELS + 64, dtype=torch.bfloat16))
        weight = _cuda_like(torch.zeros(CHANNELS, 4, dtype=torch.bfloat16))
        conv_state = _cuda_like(torch.zeros(4, CHANNELS, 3, dtype=torch.bfloat16))
        mixer = types.SimpleNamespace(_packed_conv_weight=weight)
        return mixer, src, conv_state

    def run_conv(self, mixer, src, conv_state, plan):
        return self.mod.convolve(mixer, src, plan, conv_state, 8)

    def test_conv_verdict_is_cached_across_calls(self):
        mixer, src, conv_state = self.conv_operands()
        plan = self.plan()
        for _ in range(3):
            self.assertIsNotNone(self.run_conv(mixer, src, conv_state, plan))
        self.assertEqual((self.fpc.compiles, self.fpc.launches), (1, 3))

    def test_conv_verdict_follows_the_weight_storage(self):
        mixer, src, conv_state = self.conv_operands()
        plan = self.plan()
        self.run_conv(mixer, src, conv_state, plan)
        weight = mixer._packed_conv_weight
        # The same weight object over another storage: same layout, same alignment.
        weight.data = torch.zeros(CHANNELS, 4, dtype=torch.bfloat16)
        self.run_conv(mixer, src, conv_state, plan)
        self.assertEqual(self.fpc.compiles, 2)
        # The same weight object over a misaligned view: the verdict is recomputed.
        weight.data = _misaligned((CHANNELS, 4), torch.bfloat16)
        self.run_conv(mixer, src, conv_state, plan)
        self.assertEqual(self.fpc.compiles, 3)
        # Another dtype: recomputed, and the (negative) verdict stops the launch.
        launches = self.fpc.launches
        weight.data = torch.zeros(CHANNELS, 4, dtype=torch.float32)
        self.assertIsNone(self.run_conv(mixer, src, conv_state, plan))
        self.assertEqual(self.fpc.launches, launches)

    def test_conv_verdict_follows_the_conv_pool_storage(self):
        mixer, src, conv_state = self.conv_operands()
        plan = self.plan()
        self.run_conv(mixer, src, conv_state, plan)
        conv_state.data = torch.zeros(4, CHANNELS, 3, dtype=torch.bfloat16)  # same layout
        self.run_conv(mixer, src, conv_state, plan)
        self.assertEqual(self.fpc.compiles, 2)
        # The pool now shares the weight's storage: the aliasing check must see it.
        weight = mixer._packed_conv_weight
        launches = self.fpc.launches
        weight.data = conv_state.data.view(-1)[: CHANNELS * 4].view(CHANNELS, 4)  # aliases it
        self.assertIsNone(self.run_conv(mixer, src, conv_state, plan))
        self.assertEqual(self.fpc.launches, launches)

    # ---- recurrence ----
    def recurrence_operands(self):
        def bf(*shape):
            return torch.zeros(*shape, dtype=torch.bfloat16)

        q, k, v, g = (bf(1, 4, HEADS, 128) for _ in range(4))
        beta = bf(1, 4, HEADS)
        pool = bf(4, HEADS, 128, 128)
        a_log = torch.zeros(HEADS)
        dt_bias = torch.zeros(HEADS * 128)
        mixer = types.SimpleNamespace(gate_lower_bound=-5.0, head_k_dim=128)
        return mixer, (q, k, v, g, beta, pool, a_log, dt_bias)

    def run_recurrence(self, mixer, ops, plan):
        q, k, v, g, beta, pool, a_log, dt_bias = ops
        return self.mod.recurrence(mixer, q, k, v, g, beta, pool, plan, a_log, dt_bias, "auto", 4)

    def test_constants_verdict_is_cached_across_calls(self):
        mixer, ops = self.recurrence_operands()
        plan = self.plan()
        for _ in range(3):
            self.assertIsNotNone(self.run_recurrence(mixer, ops, plan))
        self.assertEqual(self.sbh.launches, 3)

    def test_constants_verdict_follows_a_log_and_dt_bias_data(self):
        for index, shape, name in ((6, (HEADS,), "a_log"), (7, (HEADS * 128,), "dt_bias")):
            with self.subTest(name):
                mixer, ops = self.recurrence_operands()
                plan = self.plan()
                self.assertIsNotNone(self.run_recurrence(mixer, ops, plan))
                launches = self.sbh.launches
                ops[index].data = _misaligned(shape, torch.float32)  # same object, misaligned
                self.assertIsNone(self.run_recurrence(mixer, ops, plan))
                self.assertEqual(self.sbh.launches, launches)
                ops[index].data = torch.zeros(shape)  # and back to an aligned buffer
                self.assertIsNotNone(self.run_recurrence(mixer, ops, plan))
                self.assertEqual(self.sbh.launches, launches + 1)

    def test_constants_verdict_follows_the_alias_check_storage(self):
        mixer, ops = self.recurrence_operands()
        plan = self.plan()
        self.assertIsNotNone(self.run_recurrence(mixer, ops, plan))
        launches = self.sbh.launches
        pool, a_log = ops[5], ops[6]
        # a_log now lives in the state pool's storage: the op's aliasing check must stop the launch.
        a_log.data = pool.view(-1).view(torch.float32)[:HEADS]
        self.assertIsNone(self.run_recurrence(mixer, ops, plan))
        self.assertEqual(self.sbh.launches, launches)


if __name__ == "__main__":
    unittest.main()
