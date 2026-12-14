# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the K3 context host trim of the MLA ``forward_context`` predicate chain.

``MLA.forward_context`` and its helpers are taken from the source of the base revision and of
the working tree and run against stand-ins that record which context path is chosen and which
warm-ups really execute. The trim must choose the same path with the same arguments in every
case, and the moved ``use_fp8_kv_b`` expressions must be the base expressions verbatim.
"""

import ast
import functools
import itertools
import os
import sys
import types
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "kimi_kda"))
import k3_ctx_host_trim_cpu_harness as H  # noqa: E402

# The revision before the host trims. The tests that compare with it skip when it is not set or
# not in this clone.
BASE_REV = os.environ.get("K3_TRIM_BASE_REV")

NAMES = [
    "forward_context",
    "_fp8_kv_split_k_context_capable",
    "_fp8_kv_split_k_context_sm100_capable",
]
TRIM_NAMES = ["_k3_ctx_fp4_flags", "_compute_k3_ctx_fp4_flags"]


class FakeAttn:
    def __init__(self, fp4=False, fp8=True, supports=True, mla=True, num_heads=12):
        self.is_mla_enable = mla
        self.has_fp4_kv_cache = fp4
        self.has_fp8_kv_cache = fp8
        self.uses_fp4_mla_attention = mla and fp4
        self._supports = supports
        self.num_heads = num_heads
        self.calls = 0

    def supports_k3_fp8_split_k_context(self):
        self.calls += 1
        return self._supports

    def has_cached_kv_for_mla_context_warmup(self, md):
        return self.is_mla_enable and md.kv_cache_manager is not None and md.enable

    def has_cached_kv_for_mla_context(self, md):
        return self.is_mla_enable and md.kv_cache_manager is not None and md.enable and md.cached > 0

    def is_chunked_prefill_for_mla_context(self, md):
        return self.has_cached_kv_for_mla_context(md) and md.chunked


class FakeMd:
    def __init__(self, cached=0, new=100, enable=True, chunked=True):
        self.kv_cache_manager = object()
        self.enable, self.cached, self.chunked = enable, cached, chunked
        self.num_ctx_cached_tokens = cached
        self.num_ctx_tokens = new


class FakeFlashInferMd:
    pass


def build_mla_class(tree_file, names, trim_module, sm_version):
    src = tree_file.read_text()
    fns = H.extract_functions(tree_file, names, "MLA")
    events = []
    ns = {
        "TrtllmAttention": FakeAttn,
        "TrtllmAttentionMetadata": FakeMd,
        "FlashInferAttentionMetadata": FakeFlashInferMd,
        "cast": lambda t, v: v,
        "torch": torch,
        "get_sm_version": lambda: sm_version,
        "_host_trim": trim_module,
        "_K3_SPLIT_K_CONTEXT_ENABLED": True,
        "_K3_SPLIT_K_CONTEXT_SM100_ENABLED": False,
        "_K3_SPLIT_K_CONTEXT_SM100_MIN_KV_TOKENS": 4096,
        "_K3_SPLIT_K_CONTEXT_MIN_KV_TOKENS": 6144,
        "IS_CUTLASS_DSL_RUBIN_AVAILABLE": True,
        "logger": types.SimpleNamespace(warning_once=lambda *a, **k: None),
        "Optional": __import__("typing").Optional,
    }
    ns["_k3_split_k_context_worthwhile"] = lambda md: (
        md.num_ctx_cached_tokens + md.num_ctx_tokens >= 6144
    )

    @functools.cache
    def warm_fmha(num_heads, device_index):
        events.append(("warm_fmha", num_heads, device_index))

    ns["_warmup_k3_split_k_context_fmha"] = warm_fmha
    ns["mla_ctx_absorb"] = types.SimpleNamespace(
        eligible=lambda *a: False, CHECK=0, _state={"checked": 0}
    )

    @functools.cache
    def warm_cached_kv(*args):
        events.append(("warm_cached_kv",) + tuple(map(str, args)))

    def path(name):
        def f(self, *a, **k):
            events.append((name,))
            return name

        return f

    body = {
        n: path(n)
        for n in (
            "forward_absorption_context",
            "forward_context_with_chunked_prefill_fp4",
            "forward_context_with_chunked_prefill",
            "forward_context_with_chunked_prefill_splitk",
            "forward_context_with_cached_kv",
            "forward_context_default",
        )
    }
    body["cached_warmup_forward_context_with_cached_kv"] = staticmethod(warm_cached_kv)
    exec(compile(ast.Module(list(fns.values()), []), "<mla>", "exec", flags=__import__("__future__").annotations.compiler_flag), ns)
    cls = type("FakeMLA", (), {**body, **{n: ns[n] for n in fns}})
    return cls, events


def make_layer(cls, attn, fp8_weight=True):
    m = cls()
    m.mha = attn
    m.num_heads_tp = 12
    m.qk_nope_head_dim, m.qk_rope_head_dim, m.kv_lora_rank, m.v_head_dim = 128, 64, 512, 128
    m.out_scale = None
    proj = types.SimpleNamespace(
        weight=torch.zeros(4, dtype=torch.float8_e4m3fn if fp8_weight else torch.bfloat16),
        weight_scale=torch.zeros(4, dtype=torch.uint8),
        bias=None,
        supports_prequantized_input=True,
    )
    m.kv_b_proj = proj
    m.__dict__["__d"] = 1
    return m


def forward_all(cls, events, attn_kw, md_kws, layers=3):
    """Every layer of every batch through ``forward_context``; returns the path/warm-up trace."""
    mlas = [make_layer(cls, FakeAttn(**attn_kw)) for _ in range(layers)]
    out = []
    q = torch.zeros(4, 12, 192, dtype=torch.bfloat16)
    o = torch.zeros(4, 12 * 128, dtype=torch.bfloat16)
    for kw in md_kws:
        md = FakeMd(**kw)
        for m in mlas:
            r = m.forward_context(q, q, q, None, md, o, latent_cache=q)
            out.append(r)
    return out, list(events)


class MlaTrimCpuTest(unittest.TestCase):
    @property
    def base_tree(self):
        return H.base_tree_or_skip(BASE_REV, "K3_TRIM_BASE_REV")

    def ht(self, on):
        stack = H.KdaStack(H.MODULES, f"m{int(on)}{id(self)}", {"TRTLLM_K3_CTX_HOST_TRIM": "1"} if on else {})
        return stack.host_trim

    def test_same_path_and_warmups_across_cases(self):
        md_cases = [
            [dict(cached=0, new=200)],
            [dict(cached=0, new=200), dict(cached=40000, new=900), dict(cached=100, new=100)],
            [dict(cached=100, new=300, chunked=False), dict(cached=100, new=300, enable=False)],
            [dict(cached=60000, new=4000), dict(cached=60000, new=4000), dict(cached=0, new=10)],
            [dict(cached=3000, new=2000), dict(cached=1000, new=100), dict(cached=9000, new=100)],
        ]
        attn_cases = [
            dict(fp4=False, fp8=True, supports=True),
            dict(fp4=False, fp8=True, supports=False),
            dict(fp4=True, fp8=False, supports=True),
            dict(fp4=False, fp8=False, supports=False),
            dict(mla=False),
        ]
        for sm, md_kws, attn_kw in itertools.product((100, 107), md_cases, attn_cases):
            base_cls, base_ev = build_mla_class(self.base_tree / "mla.py", NAMES, None, sm)
            trim_cls, trim_ev = build_mla_class(H.MODULES / "mla.py", NAMES + TRIM_NAMES, self.ht(True), sm)
            b = forward_all(base_cls, base_ev, attn_kw, md_kws)
            t = forward_all(trim_cls, trim_ev, attn_kw, md_kws)
            self.assertEqual(b, t, (sm, md_kws, attn_kw))

    def test_trim_off_is_base(self):
        base_cls, base_ev = build_mla_class(self.base_tree / "mla.py", NAMES, None, 107)
        off_cls, off_ev = build_mla_class(H.MODULES / "mla.py", NAMES + TRIM_NAMES, self.ht(False), 107)
        kws = [dict(cached=40000, new=900)] * 3
        self.assertEqual(
            forward_all(base_cls, base_ev, {}, kws), forward_all(off_cls, off_ev, {}, kws)
        )

    def test_moved_flag_expressions_are_verbatim(self):
        base_fn = H.extract_functions(
            self.base_tree / "mla.py", ["forward_context_with_chunked_prefill_fp4"], "MLA"
        )["forward_context_with_chunked_prefill_fp4"]
        trim_fn = H.extract_functions(H.MODULES / "mla.py", ["_compute_k3_ctx_fp4_flags"], "MLA")[
            "_compute_k3_ctx_fp4_flags"
        ]

        def assigns(fn):
            return {
                n.targets[0].id: ast.dump(n.value)
                for n in ast.walk(fn)
                if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in ("use_fused_split_k_merge", "use_fp8_kv_b")
            }

        b, t = assigns(base_fn), assigns(trim_fn)
        self.assertEqual(set(b), {"use_fused_split_k_merge", "use_fp8_kv_b"})
        self.assertEqual(b, t)

    def test_fp4_flags_memo_invalidation(self):
        ht = self.ht(True)
        cls, _ = build_mla_class(H.MODULES / "mla.py", NAMES + TRIM_NAMES, ht, 107)
        attn = FakeAttn(fp4=True, fp8=False, supports=True)
        m = make_layer(cls, attn)
        q = torch.zeros(2, dtype=torch.bfloat16)
        o = torch.zeros(2, dtype=torch.bfloat16)
        first = m._k3_ctx_fp4_flags(attn, q, o)
        self.assertEqual(first, (True, True))
        calls = attn.calls
        for _ in range(5):
            self.assertEqual(m._k3_ctx_fp4_flags(attn, q, o), first)
        self.assertEqual(attn.calls, calls)  # served from the memo
        # Every input of the expressions invalidates the memo.
        self.assertEqual(m._k3_ctx_fp4_flags(attn, q.float(), o), (False, False))  # q dtype
        self.assertEqual(m._k3_ctx_fp4_flags(attn, q, o.float()), (False, False))  # output dtype
        m.out_scale = torch.ones(1)
        self.assertEqual(m._k3_ctx_fp4_flags(attn, q, o), (False, False))
        m.out_scale = None
        self.assertEqual(m._k3_ctx_fp4_flags(attn, q, o), (True, True))
        m.kv_b_proj.weight = torch.zeros(4, dtype=torch.bfloat16)  # new weight object and dtype
        self.assertEqual(m._k3_ctx_fp4_flags(attn, q, o), (True, False))
        m.kv_b_proj.weight.data = torch.zeros(4, dtype=torch.float8_e4m3fn)  # same object, new dtype
        self.assertEqual(m._k3_ctx_fp4_flags(attn, q, o), (True, True))
        m.kv_b_proj.weight_scale = torch.zeros(4, dtype=torch.float32)
        self.assertEqual(m._k3_ctx_fp4_flags(attn, q, o), (True, False))
        m.kv_b_proj = types.SimpleNamespace(
            weight=m.kv_b_proj.weight, weight_scale=torch.zeros(4, dtype=torch.uint8), bias=None
        )
        self.assertEqual(m._k3_ctx_fp4_flags(attn, q, o), (True, False))  # no prequantized flag, no quant_config

    def test_fp4_flags_memo_matches_compute_over_cases(self):
        ht = self.ht(True)
        cls, _ = build_mla_class(H.MODULES / "mla.py", NAMES + TRIM_NAMES, ht, 107)
        for fp4, fp8, supports in itertools.product((False, True), repeat=3):
            attn = FakeAttn(fp4=fp4, fp8=fp8, supports=supports)
            m = make_layer(cls, attn)
            for qd, od in itertools.product((torch.bfloat16, torch.float16), repeat=2):
                q, o = torch.zeros(1, dtype=qd), torch.zeros(1, dtype=od)
                for _ in range(2):
                    self.assertEqual(
                        m._k3_ctx_fp4_flags(attn, q, o), m._compute_k3_ctx_fp4_flags(attn, q, o)
                    )


if __name__ == "__main__":
    unittest.main()
