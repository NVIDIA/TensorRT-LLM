# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the K3 context host trim of the FlashInfer KDA prefill break.

The base source (``BASE_REV``) and the working tree run the same scenarios with the kernels
replaced by recorders; the trim must launch the same kernels with the same arguments (shapes,
strides, offsets and content bytes) and leave the same pool bytes. Run with
``python -m unittest`` or pytest; no GPU and no ``tensorrt_llm`` import is needed.
"""

import os
import sys
import types
import unittest

import torch

sys.path.insert(0, os.path.dirname(__file__))
import k3_ctx_host_trim_cpu_harness as H  # noqa: E402

# The revision before the host trims. The tests that compare with it skip when it is not set or
# not in this clone.
BASE_REV = os.environ.get("K3_TRIM_BASE_REV")
SLOTS = 8
ALL_ON = {"TRTLLM_K3_CTX_HOST_TRIM": "1"}


def make_pool(dtype, offset_elems=0, seed=1):
    g = torch.Generator().manual_seed(seed)
    flat = torch.randn(SLOTS * H.HEADS * 128 * 128 + 64, generator=g).to(dtype)
    return flat[offset_elems : offset_elems + SLOTS * H.HEADS * 128 * 128].view(
        SLOTS, H.HEADS, 128, 128
    )


class Scenario:
    """One stack plus its pools, metadata and mixers, driven through a list of forwards."""

    def __init__(self, stack, pool_dtype=torch.float32, trim=False, fuse=True, f32=True,
                 pool_offset=0, layers=3, state_dtype=torch.int32):  # fmt: skip
        self.stack = stack
        self.old = H.install_op_stubs(stack)
        self.md = H.FakeMambaMetadata(state_dtype=state_dtype)
        self.mixers = [H.fake_mixer(stack, fuse_conv=fuse, f32_consts=f32) for _ in range(layers)]
        self.pools = [make_pool(pool_dtype, pool_offset, seed=10 + i) for i in range(layers)]
        cg = torch.Generator().manual_seed(5)
        self.convs = [
            torch.randn(SLOTS, 3 * H.PROJ, 3, generator=cg).to(torch.bfloat16) for _ in range(layers)
        ]
        self.glue = stack.mixer_glue()
        self.gen = torch.Generator().manual_seed(3)

    def close(self):
        H.remove_op_stubs(self.old)

    def forward(self, lens, slots, has_init, rows=None):
        """One batch through every layer; ``rows`` > sum(lens) models graph padding."""
        n_tok = sum(lens)
        rows = rows or n_tok
        self.md.prepare(lens, slots, has_init)
        attn = type("A", (), {})()
        attn.num_contexts = len(lens)
        attn.num_tokens = n_tok
        attn.seq_lens = torch.tensor(lens)
        outs = []
        for mixer, pool, conv in zip(self.mixers, self.pools, self.convs):
            cache = type("C", (), {"conv": conv, "temporal": pool})()
            attn.kv_cache_manager = type("M", (), {"mamba_layer_cache": lambda s, i, c=cache: c})()
            attn.mamba_metadata = self.md
            ci = torch.randn(rows, 3 * H.PROJ, generator=self.gen).to(torch.bfloat16)
            g = torch.randn(1, rows, H.HEADS, H.HEAD_DIM, generator=self.gen).to(torch.bfloat16)
            beta = torch.randn(1, rows, H.HEADS, generator=self.gen).to(torch.bfloat16)
            out = torch.zeros(1, rows, H.HEADS, H.HEAD_DIM, dtype=torch.bfloat16)
            self.glue(mixer, ci, g, beta, attn, out)
            outs.append(out)
        return outs


def run(stack, forwards, **kw):
    s = Scenario(stack, **kw)
    try:
        outs = [s.forward(*f) for f in forwards]
    finally:
        s.close()
    pools = [p.clone() for p in s.pools]
    return outs, pools, list(stack.recorder.events)


FORWARDS_MIXED = [
    # (lens, slots, has_init, padded rows)
    ([5], [0], [False], None),
    ([5], [0], [False], 8),
    ([7, 3], [1, 2], [False, True], None),
    ([7, 3], [1, 2], [True, True], 16),
    ([9], [3], [True], None),  # new metadata views, new batch
    ([4, 4, 4, 4], [0, 1, 2, 3], [False, True, False, True], 20),
    ([2, 3, 4, 5, 6, 7, 8, 9], [0, 1, 2, 3, 4, 5, 6, 7], [True] * 8, None),
    ([6], [5], [False], 6),
]


class KdaTrimCpuTest(unittest.TestCase):
    @property
    def base_tree(self):
        return H.base_tree_or_skip(BASE_REV, "K3_TRIM_BASE_REV")

    def stacks(self, trim_env=ALL_ON):
        base = H.KdaStack(self.base_tree, "k3b", {})
        trim = H.KdaStack(H.MODULES, "k3t", trim_env)
        return base, trim

    def assert_same(self, base_run, trim_run):
        b_out, b_pools, b_ev = base_run
        t_out, t_pools, t_ev = trim_run
        self.assertEqual(len(b_ev), len(t_ev))
        for i, (be, te) in enumerate(zip(b_ev, t_ev)):
            self.assertEqual(be, te, f"launch {i} differs: {be[0]} vs {te[0]}")
        for bo, to in zip(b_out, t_out):
            for a, b in zip(bo, to):
                self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))
        for a, b in zip(b_pools, t_pools):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))

    # ---------------------------------------------------------------- gating
    def test_master_unset_all_items_off(self):
        stack = H.KdaStack(H.MODULES, "k3off", {})
        ht = stack.host_trim
        self.assertFalse(
            ht.KDA_VALIDATE or ht.KDA_CONST or ht.KDA_DIRECT or ht.KDA_LAUNCH or ht.MLA_STATIC
        )

    def test_master_on_all_items_on(self):
        ht = H.KdaStack(H.MODULES, "k3on", ALL_ON).host_trim
        self.assertTrue(
            ht.KDA_VALIDATE and ht.KDA_CONST and ht.KDA_DIRECT and ht.KDA_LAUNCH and ht.MLA_STATIC
        )

    # ------------------------------------------------------- launch equality
    def test_launches_equal_all_items(self):
        for pool_dtype in (torch.float32, torch.bfloat16):
            for f32 in (True, False):
                base, trim = self.stacks()
                self.assert_same(
                    run(base, FORWARDS_MIXED, pool_dtype=pool_dtype, f32=f32),
                    run(trim, FORWARDS_MIXED, pool_dtype=pool_dtype, f32=f32),
                )

    def test_launches_equal_each_item_alone(self):
        for item in ("KDA_VALIDATE", "KDA_CONST"):
            base, trim = self.stacks()
            trim.set_trim(KDA_VALIDATE=False, KDA_CONST=False)
            trim.set_trim(**{item: True})
            self.assert_same(run(base, FORWARDS_MIXED), run(trim, FORWARDS_MIXED))

    def test_flag_off_path_equal(self):
        base, trim = self.stacks({})
        self.assert_same(run(base, FORWARDS_MIXED), run(trim, FORWARDS_MIXED))

    def test_request_counts_1_to_8_padded_and_not(self):
        for n in range(1, 9):
            lens = [3 + i for i in range(n)]
            fw = [
                (lens, list(range(n)), [i % 2 == 0 for i in range(n)], None),
                (lens, list(range(n)), [i % 2 == 1 for i in range(n)], sum(lens) + 13),
                (lens, list(range(n)), [True] * n, sum(lens) + 1),
            ]
            base, trim = self.stacks()
            self.assert_same(run(base, fw), run(trim, fw))

    def test_plan_used_and_shared_across_layers(self):
        _, trim = self.stacks()
        s = Scenario(trim, layers=5)
        try:
            s.forward([5, 6], [0, 1], [False, True])
            plan = s.md._k3_ctx_trim_plan
            s.forward([5, 6], [0, 1], [False, True])  # same count, fresh prepare views
            self.assertIsNot(s.md._k3_ctx_trim_plan, plan)
            plan2 = s.md._k3_ctx_trim_plan
            # Replay of the same batch (no prepare in between): the plan object is reused.
            attn_plan = trim.prefill.get_prefill_plan(s.md, 2)
            self.assertIs(attn_plan, plan2)
            self.assertIs(trim.prefill.get_prefill_plan(s.md, 2), plan2)
            # A different request count rebuilds it.
            self.assertIsNot(trim.prefill.get_prefill_plan(s.md, 1), plan2)
        finally:
            s.close()

    def test_reset_validation_runs_once_per_pool_layout(self):
        _, trim = self.stacks()
        calls = []
        orig = trim.rsc.plan_recurrent_state_rows_reset
        trim.prefill.plan_recurrent_state_rows_reset = lambda p: calls.append(1) or orig(p)
        s = Scenario(trim, layers=3)
        try:
            for f in FORWARDS_MIXED:
                s.forward(*f)
        finally:
            s.close()
        self.assertEqual(len(calls), 3)  # one per layer, all forwards

    # -------------------------------------------------- invalidation / errors
    def test_unsupported_layouts_raise_like_base(self):
        cases = {
            "misaligned pool": dict(pool_offset=1),
            "int64 slot indices": dict(state_dtype=torch.int64),
        }
        for name, kw in cases.items():
            base, trim = self.stacks()
            errs = []
            for stack in (base, trim):
                s = Scenario(stack, layers=1, **kw)
                try:
                    with self.assertRaises(ValueError) as cm:
                        s.forward([5], [0], [False])
                    errs.append(str(cm.exception))
                finally:
                    s.close()
            self.assertEqual(errs[0], errs[1], name)
            self.assertEqual(len(base.recorder.events), len(trim.recorder.events), name)

    def test_row_count_errors_like_base(self):
        base, trim = self.stacks()
        msgs = []
        for stack in (base, trim):
            s = Scenario(stack, layers=1)
            try:
                s.md.prepare([5], [0], [False])
                attn = type("A", (), {})()
                attn.num_contexts, attn.num_tokens = 1, 9  # more tokens than rows given
                attn.seq_lens = torch.tensor([9])
                attn.mamba_metadata = s.md
                cache = type("C", (), {"conv": s.convs[0], "temporal": s.pools[0]})()
                attn.kv_cache_manager = type("M", (), {"mamba_layer_cache": lambda self_, i: cache})()
                ci = torch.zeros(5, 3 * H.PROJ).to(torch.bfloat16)
                g = torch.zeros(1, 5, H.HEADS, H.HEAD_DIM).to(torch.bfloat16)
                beta = torch.zeros(1, 5, H.HEADS).to(torch.bfloat16)
                out = torch.zeros(1, 5, H.HEADS, H.HEAD_DIM, dtype=torch.bfloat16)
                with self.assertRaises(ValueError) as cm:
                    s.glue(s.mixers[0], ci, g, beta, attn, out)
                msgs.append(str(cm.exception))
            finally:
                s.close()
        self.assertEqual(msgs[0], msgs[1])

    def test_buffer_reallocation_invalidates(self):
        """A metadata buffer replaced by one of another dtype must not reuse the old verdict."""
        base, trim = self.stacks()
        for stack in (base, trim):
            s = Scenario(stack, layers=1)
            try:
                s.forward([4], [0], [False])
                s.md.state_indices = torch.zeros(16, dtype=torch.int64)
                with self.assertRaises(ValueError):
                    s.forward([4], [0], [False])
            finally:
                s.close()

    def test_no_stale_plan_after_gc_id_reuse(self):
        """Plans hold the buffers they were built from, so a recycled id() cannot match."""
        _, trim = self.stacks()
        s = Scenario(trim, layers=1)
        try:
            s.forward([4], [0], [False])
            old_plan = s.md._k3_ctx_trim_plan
            ids = set()
            for _ in range(20):
                s.md.has_initial_states = torch.zeros(16, dtype=torch.bool)
                ids.add(id(s.md.has_initial_states))
                s.forward([4], [0], [False])
                self.assertIsNot(s.md._k3_ctx_trim_plan, old_plan)
                old_plan = s.md._k3_ctx_trim_plan
                self.assertIs(old_plan.has_init, s.md.has_initial_states)
        finally:
            s.close()

    def test_unfused_convolution_falls_back(self):
        base, trim = self.stacks()
        fw = [([5, 6], [0, 1], [False, True], None)]
        self.assert_same(run(base, fw, fuse=False), run(trim, fw, fuse=False))

    # ---------------------------------------------------------------- direct ops
    def test_direct_ops_same_launches(self):
        """With KDA_DIRECT the registered implementations are called, with the same arguments."""
        for items in (dict(KDA_DIRECT=True), dict(KDA_DIRECT=True, KDA_VALIDATE=False, KDA_CONST=False)):
            base, trim = self.stacks()
            trim.set_trim(**items)
            calls = []
            old = H.install_op_stubs(trim)
            ns = torch.ops.trtllm
            H.remove_op_stubs(old)
            for name in ("kda_prefill_conv", "kda_prefill_flashinfer"):
                fn = getattr(ns, name)
                trim.prefill._DIRECT_IMPLS[name] = (
                    lambda *a, _f=fn, _n=name: (calls.append(_n), _f(*a))[1]
                )
            self.assert_same(run(base, FORWARDS_MIXED), run(trim, FORWARDS_MIXED))
            self.assertEqual(calls.count("kda_prefill_conv"), 3 * len(FORWARDS_MIXED))
            self.assertEqual(calls.count("kda_prefill_flashinfer"), 3 * len(FORWARDS_MIXED))

    def test_direct_off_uses_dispatcher_and_unavailable_impl_falls_back(self):
        _, trim = self.stacks()
        trim.set_trim(KDA_DIRECT=False)
        trim.prefill._DIRECT_IMPLS["kda_prefill_conv"] = lambda *a: self.fail("direct used while off")
        s = Scenario(trim, layers=1)
        try:
            s.forward([5], [0], [False])
        finally:
            s.close()
        trim.prefill._DIRECT_IMPLS.clear()
        trim.set_trim(KDA_DIRECT=True)  # the ops module is not importable here: dispatcher fallback
        old = H.install_op_stubs(trim)
        try:
            self.assertIs(trim.prefill._kda_op("kda_prefill_conv"), torch.ops.trtllm.kda_prefill_conv)
        finally:
            H.remove_op_stubs(old)
        self.assertIs(trim.prefill._DIRECT_IMPLS["kda_prefill_conv"], False)

    # ------------------------------------------------------------ no-op casts
    def test_no_cast_launches_for_noop_conversions(self):
        base, trim = self.stacks()
        beta_bf16 = torch.zeros(1, 4, 2, dtype=torch.bfloat16)
        self.assertIs(trim.prefill._bf16_operand(beta_bf16), beta_bf16)
        self.assertEqual(trim.prefill._bf16_operand(beta_bf16.float()).dtype, torch.bfloat16)
        a = torch.zeros(2)
        self.assertIs(trim.prefill._f32_contiguous_operand(a), a)
        self.assertEqual(trim.prefill._f32_contiguous_operand(a.bfloat16()).dtype, torch.float32)
        nc = torch.zeros(4, 2).t()
        self.assertTrue(trim.prefill._f32_contiguous_operand(nc).is_contiguous())


class EngagementLogTest(unittest.TestCase):
    """With ``TRTLLM_K3_CTX_HOST_TRIM=1`` the first KDA prefill of a process logs one INFO line.

    Each stack loads its own copy of the modules, as a new process would. These tests need neither
    a base revision nor a GPU.
    """

    LINE = (
        "K3 context host trim engaged (TRTLLM_K3_CTX_HOST_TRIM=1): "
        "first KDA prefill in this process"
    )
    FORWARDS = [
        ([5], [0], [False], None),
        ([7, 3], [1, 2], [False, True], 16),
    ]
    ITEMS = ("KDA_VALIDATE", "KDA_CONST", "KDA_DIRECT", "KDA_LAUNCH", "MLA_STATIC")

    def info_lines(self, trim_env, forwards=FORWARDS, items=None, **run_kw):
        """Every ``logger.info`` line of the prefill module over two runs of ``forwards``."""
        stack = H.KdaStack(H.MODULES, "k3log", trim_env)
        stack.set_trim(**(items or {}))
        lines = []
        stack.prefill.logger = types.SimpleNamespace(info=lines.append)
        run(stack, forwards, **run_kw)
        run(stack, forwards, **run_kw)  # more layer calls in the same process add nothing
        return lines

    def test_master_on_logs_once(self):
        self.assertEqual(self.info_lines(ALL_ON), [self.LINE])

    def test_master_off_logs_nothing(self):
        self.assertEqual(self.info_lines({}), [])

    def test_line_reports_the_master(self):
        """Also logged with every item switched off, and when the base path serves the call."""
        items_off = dict.fromkeys(self.ITEMS, False)
        self.assertEqual(self.info_lines(ALL_ON, items=items_off), [self.LINE])
        unfused = [([5, 6], [0, 1], [False, True], None)]
        self.assertEqual(self.info_lines(ALL_ON, unfused, fuse=False), [self.LINE])


if __name__ == "__main__":
    unittest.main()
