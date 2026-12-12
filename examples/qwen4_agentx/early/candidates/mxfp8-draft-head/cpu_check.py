#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only source/ABI check. No engine import, CUDA initialization, weights, or downloads.

python -IB cpu_check.py /absolute/path/to/patched/worktree [--torch-site /matching/site-packages]
Exit 0 on success, nonzero on a failed assertion/import. The stdout lines are diagnostics, not perf.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib
import logging
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, NamedTuple

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    TZ="UTC",
    LC_ALL="C",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("repo", type=Path)
p.add_argument("--torch-site", type=Path)
args = p.parse_args()
if args.torch_site:
    sys.path.append(str(args.torch_site.resolve(strict=True)))
torch = importlib.import_module("torch")

R = args.repo.resolve(strict=True)
T = R / "tensorrt_llm/_torch"
F = T / "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py"
MX = T / "modules/mxfp8_draft_head.py"
HC = F.parent / "ops/hc/qwen4_exp_hc_decode_rows_tc__decode.py"
WORKER = T / "speculative/eagle3.py"
BASE = "b6155672f2fe81d47a8e239121daf13e201f6465"
SHELL = "ModelingV2Qwen38FlashNextFp8Sm10xDefault"
LOGGER = logging.getLogger("cpu-check")
DT = torch.bfloat16


def git(*args):
    return subprocess.check_output(["git", "-C", str(R), *args], text=True).strip()


def node(tree, name) -> Any:
    return next(n for n in tree.body if getattr(n, "name", None) == name)


def definitions(path, names, ns: dict[str, Any], *, cls=None, base=None) -> dict[str, Any]:
    """Compile the selected definitions verbatim; skip unrelated module-level GPU imports."""
    tree = ast.parse(path.read_text(), filename=str(path))
    scope = node(tree, cls) if cls else tree
    selected = [node(scope, name) for name in names]
    if base:
        scope.body = selected
        scope.bases = [ast.Name(id=base, ctx=ast.Load())]
        selected = [scope]
    tree.body = [
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *selected,
    ]
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), ns)
    return ns


def module(name, **members):
    result = types.ModuleType(name)
    vars(result).update(members)
    sys.modules[name] = result
    return result


def check_isolation():
    assert git("rev-parse", "HEAD") == BASE
    rel = str(F.relative_to(R))
    assert git("diff", "--name-only", BASE) == rel and not git("diff", "--cached", "--name-only")
    old = ast.parse(git("show", f"{BASE}:{rel}"))
    new = ast.parse(F.read_text())
    # The only changed code inside the old layer is its head mix extraction. The target forward,
    # draft forward, shell loading, all graph/phase/position logic and sampling are unchanged.
    for name in (SHELL, "MTPLayer", "DecodeTarget", "PrefillTarget", "Qwen4ExpDefaultModelingV2"):
        before, after = node(old, name), node(new, name)
        for func in before.body:
            if isinstance(func, ast.FunctionDef) and (name, func.name) != (
                "MTPLayer",
                "shared_head",
            ):
                assert ast.dump(func) == ast.dump(node(after, func.name)), (name, func.name)
    old_mix = node(node(old, "MTPLayer"), "shared_head").body[1:4]
    new_mix = node(node(new, "MTPLayer"), "head_input").body[1:4]
    assert [ast.dump(n) for n in old_mix] == [ast.dump(n) for n in new_mix]
    print("PASS base, index, target/draft-forwards unchanged, exact draft mixer operands")


def setup():
    q = definitions(
        MX,
        ["quantize_mxfp8_rows", "dequantize_mxfp8_rows", "default_slice_blocks", "MXFP8DraftHead"],
        dict(torch=torch, MAX_ROWS=16, INT64_MIN=-(1 << 63), _QUANT_ROWS=4096, logger=LOGGER),
    )
    ref1 = definitions(HC, ["_reference_first"], dict(torch=torch, GEOMETRIES=((2048, 256),)))
    ref2 = definitions(HC, ["reference"], dict(torch=torch), cls="Qwen4ExpHcDecodeRowsMix")
    core = NS(
        hidden=2048,
        attn_tp_size=4,
        mapping=NS(moe_tp_size=4),
        hc_count=4,
        hc_lowrank=256,
        eps=1e-6,
        hc_rows_tc=True,
        _mtp=NS(
            fhc_norm=torch.randn(8192).to(DT) * 0.02,
            fhc_first=(torch.randn(256, 8192).to(DT) * 0.01).T,
            fhc_up=(torch.randn(8192, 256).to(DT) * 0.01).T,
        ),
    )
    m: dict[str, Any] = dict(
        torch=torch,
        NamedTuple=NamedTuple,
        _TpPartial=type("Partial", (), {}),
        _HC_ROWS_TC_MIN_ROWS=1,
        _HC_ROWS_TC_MAX_ROWS=16,
        logger=LOGGER,
        _QWEN4_35B_A3B_SHAPE=(40, 2048, 256, 16, 32, 248320),
        qwen4_exp_hc_decode_rows_first=ref1["_reference_first"],
        qwen4_exp_hc_decode_rows_mix=lambda *a: ref2["reference"](None, *a),
    )
    definitions(F, ["_hc_site", "MTPLayer", "_MtpDraftHead"], m)
    layer = m["MTPLayer"](core, None)
    return q, m, core, layer


def check_mix_quant(q, m, core, layer):
    # True K/H/C/rank, bounded synthetic vocabulary. Compare the adapter to the stock branch
    # on already-selected rows, not to a projection of an arbitrary residual slice.
    w = torch.randn(67, 2048).to(DT)
    initial = w.clone()
    v, s = q["quantize_mxfp8_rows"](w)
    deq = q["dequantize_mxfp8_rows"](v, s)
    assert torch.isfinite(deq).all() and torch.equal(w, initial)
    assert q["default_slice_blocks"](2048) == 8
    golden = []
    layer.logits_processor = NS(forward=lambda x, *_: golden.append(x.clone()) or x.float() @ deq.T)

    class CPUProjection:
        k = 2048
        supports = q["MXFP8DraftHead"].supports

        def sample(self, x, out=None):
            assert torch.equal(x, golden[-1]) and x.dtype == DT and x.is_contiguous()
            ids = (x.float() @ deq.T).argmax(-1).int()
            return ids if out is None else out.copy_(ids)

    adapter = m["_MtpDraftHead"](layer, CPUProjection())
    assert [adapter.supports(n) for n in (0, 1, 4, 16, 17)] == [False, True, True, True, False]
    for b in (1, 4):
        h = torch.randn(b * 3, 8192).to(DT)[1::3]
        prior = h.clone()
        logits = layer.shared_head(h, None, None, True)
        buf = torch.full((5, b), -1, dtype=torch.int32)
        got = adapter.sample(h, out=buf[2])
        assert got.data_ptr() == buf[2].data_ptr() and torch.equal(got, logits.argmax(-1).int())
        assert torch.equal(h, prior) and torch.all(buf[[0, 1, 3, 4]] == -1)
        assert torch.equal(got, adapter.sample(h))
    # Actual production quantizer on a crafted cross-rank near tie: no accuracy inference.
    w = torch.zeros(2, 2048, dtype=DT)
    w[:, 0] = torch.tensor([1.0, 1.0078125], dtype=DT)
    x = torch.zeros(1, 2048, dtype=DT)
    x[:, 0] = 1
    v, s = q["quantize_mxfp8_rows"](w)
    z = q["dequantize_mxfp8_rows"](v, s)
    assert (x @ w.T).argmax().item() == 1 and (x.float() @ z.T).argmax().item() == 0
    print(
        "PASS synthetic Qwen4 8192->2048 mixer, stock quantizer, row order, out alias, no carry mutation"
    )
    print("PASS constructed near tie: BF16 winner 1, MXFP8 reference winner 0 (not a model metric)")


def check_build(q, m, core, layer):
    class Base:
        def cache_derived_state(self):
            pass

    m["Base"] = Base
    definitions(F, ["cache_derived_state"], m, cls=SHELL, base="Base")

    # Only the CUDA capability/allocation boundary is mocked. Guard and quantization are real.
    class Weight:
        is_cuda = True
        value = torch.randn(7, 2048).to(DT)

        def detach(self):
            return self.value

    w = Weight()
    worker: Any = NS(draft_head=None, key_exchange=object())
    shell = m[SHELL]()
    shell.model = core
    shell.spec_worker = worker
    shell.lm_head = NS(weight=w)
    shell.spec_config = NS(
        draft_lm_head_dtype="mxfp8",
        use_rejection_sampling=False,
        use_relaxed_acceptance_for_thinking=False,
    )
    shell.draft_model = NS(mtp_layers=[layer])
    calls = []

    def build(head, mapping, exchange):
        assert head is shell.lm_head and mapping is core.mapping and exchange is worker.key_exchange
        v, s = q["quantize_mxfp8_rows"](head.weight.detach())
        calls.append(1)
        return NS(values=v, scales=s, keys=torch.full((16,), -(1 << 63), dtype=torch.int64))

    pkg = "tensorrt_llm._torch.modules.mxfp8_draft_head"
    module(pkg, build_mxfp8_draft_head=build, quantize_mxfp8_rows=q["quantize_mxfp8_rows"])
    for obj, field, value in [
        (shell, "spec_config", None),
        (shell.spec_config, "draft_lm_head_dtype", "auto"),
        (w, "is_cuda", False),
        (core, "hidden", 2560),
        (core, "attn_tp_size", 1),
        (core.mapping, "moe_tp_size", 1),
        (shell, "spec_worker", None),
        (worker, "key_exchange", None),
        (shell.spec_config, "use_rejection_sampling", True),
        (shell.spec_config, "use_relaxed_acceptance_for_thinking", True),
    ]:
        prev = getattr(obj, field)
        setattr(obj, field, value)
        shell.cache_derived_state()
        setattr(obj, field, prev)
        assert worker.draft_head is None and not calls, field
    shell.cache_derived_state()
    obj = getattr(worker, "draft_head")
    assert isinstance(obj, m["_MtpDraftHead"])
    h = obj.head
    assert obj.layer is layer and len(calls) == 1
    pointers = [t.data_ptr() for t in (h.values, h.scales, h.keys)]
    w.value.fill_(1.5)
    shell.cache_derived_state()
    assert worker.draft_head is obj and len(calls) == 1
    assert pointers == [t.data_ptr() for t in (h.values, h.scales, h.keys)]
    assert torch.equal(q["dequantize_mxfp8_rows"](h.values, h.scales), w.value.float())
    print(
        "PASS opt-in and 10 ineligible configurations; refit updates quantized bytes at stable addresses"
    )


def loop_globals():
    pkg = "tensorrt_llm._torch"
    module(pkg + ".attention.backends.sparse.dsa", is_dsa_cache_manager=lambda _: False)
    n = dict(
        torch=torch,
        contextlib=contextlib,
        __package__=pkg + ".speculative",
        MTPIndexShareMetadata=type("Ix", (), {}),
    )
    definitions(T / "speculative/mtp.py", ["_select_mtp_position_ids"], n)
    definitions(
        WORKER, ["_forward_linear_draft_loop", "_step0_gather_ids"], n, cls="Eagle3OneModelWorker"
    )
    return n


def loop_metadata(b, advanced):
    md = NS(
        _seq_lens=torch.full((b,), 4),
        _seq_lens_cuda=torch.full((b,), 4),
        kv_lens_cuda=torch.full((b,), 64),
        on_update=lambda: None,
        update_for_spec_dec=lambda: None,
        num_ctx_tokens=0,
        kv_cache_manager=None,
    )
    md.seq_lens_cuda = md._seq_lens_cuda
    return md, NS(
        runtime_draft_len=3,
        wants_advanced_draft_sampling=advanced,
        max_num_requests=b,
        batch_indices_cuda=torch.arange(b),
    )


def check_loop(n, m, *, b=1, epilogue=True, advanced=False, guided=False, d2t=False, adp=False):
    k = 3
    counts = torch.arange(b, dtype=torch.int32) % 4 + 1
    idx = 4 * torch.arange(b) + counts.long() - 1
    accepted = torch.arange(b * 4, dtype=torch.int32).reshape(b, 4) + 17
    h = torch.arange(4 * b, dtype=torch.float32)[:, None].repeat(1, 8192).to(DT)
    pos = torch.arange(4 * b).repeat(3, 1, 1) + torch.tensor([10, 100, 1000])[:, None, None]
    md, spec = loop_metadata(b, advanced)

    def epi(seq, acc, hidden, p, seq_out, kv, *_, accepted_tokens, last_out, hidden_compact):
        assert not hidden_compact and torch.equal(acc, counts)
        last_out.copy_(accepted_tokens[torch.arange(b), counts.long() - 1])
        seq_out.fill_(1)
        kv.sub_(k - acc)
        return NS(gather_ids=idx, hidden=hidden[idx], positions=lambda j: p[..., idx] + j)

    n["step0_epilogue"] = epi
    seen = []
    fallbacks = []
    buffers = []

    def draft_forward(_draft, inputs, _spec, i):
        if i:
            assert torch.equal(inputs["hidden_states"], seen[i - 1])
            assert torch.equal(inputs["position_ids"], pos[..., idx] + i)
            assert torch.equal(inputs["input_ids"], torch.arange(b, dtype=torch.int32) + 100 * i)
        hidden = h if not i else seen[-1] + 1
        seen.append(hidden[idx].clone() if i == 0 else hidden.clone())
        return hidden, None

    def sample_ref(x, out=None):
        i = len(seen) - 1
        assert torch.equal(x, seen[i][:, :2048])
        ids = torch.arange(b, dtype=torch.int32) + 100 * (i + 1)
        buffers.append(out)
        return ids if out is None else out.copy_(ids)

    proj = NS(supports=lambda rows: 0 < rows <= 16, sample=sample_ref)
    # Expensive mixer checked separately; its interface here is deliberately non-mutating.
    top = m["_MtpDraftHead"](NS(head_input=lambda x: x[:, :2048]), proj)
    guide = (
        NS(add_draft_batch=lambda *a, **kw: None, execute_draft_batch=lambda *a, **kw: None)
        if guided
        else None
    )
    worker = NS(
        is_mtp_eagle=True,
        spec_decode_fast_paths=True,
        guided_decoder=guide,
        draft_head=top,
        _d2t=object() if d2t else None,
        _draft_takes_kept_rows=False,
        _draft_folds_kv_lens_increment=False,
        model_config=NS(mapping=NS(enable_lm_head_tp_in_adp=adp)),
        sa_enhancer=None,
        _run_draft_forward=draft_forward,
        _step0_draft_layer_picks_rows=lambda *_: False,
        _step0_gather_ids=n["_step0_gather_ids"],
        _fused_draft_head_for=lambda *_: None,
        draft_kv_cache_context=lambda a, *_, **kw: contextlib.nullcontext(a),
    )

    def baseline(logits, _spec, rows, *, draft_step, out, **_):
        assert rows == b and torch.equal(logits, seen[draft_step])
        fallbacks.append(draft_step)
        ids = torch.arange(rows, dtype=torch.int32) + 100 * (draft_step + 1)
        return ids if out is None else out.copy_(ids)

    worker.sample_draft_tokens = baseline
    model = NS(mtp_layers=[NS(shared_head=lambda x, *_: x)], lm_head=lambda x: x)
    d, all_ids = n["_forward_linear_draft_loop"](
        worker,
        dict(input_ids=torch.arange(4 * b), position_ids=pos, attn_metadata=md),
        md,
        spec,
        model,
        None,
        0,
        b,
        counts,
        None,
        accepted,
        md.seq_lens_cuda.clone() if epilogue else None,
    )
    eligible = not (advanced or guided or d2t or adp or b > 16)
    assert (
        len(seen) == 3
        and len(buffers) == 3 * int(eligible)
        and len(fallbacks) == 3 * int(not eligible)
    )
    check_loop_outputs(d, all_ids, accepted, counts, buffers, epilogue and not guided)


def check_loop_outputs(d, all_ids, accepted, counts, buffers, buffered):
    b = counts.numel()
    expected = torch.arange(b, dtype=torch.int32)[:, None] + torch.tensor(
        [100, 200, 300], dtype=torch.int32
    )
    assert torch.equal(d, expected) and d.dtype == torch.int32
    if buffered:
        assert all_ids is not None and torch.equal(all_ids[:, 1:], expected)
        assert torch.equal(all_ids[:, 0], accepted[torch.arange(b), counts.long() - 1])
        for i, out in enumerate(buffers):
            assert out.data_ptr() == all_ids[:, i + 1].data_ptr()
    else:
        assert all_ids is None and all(out is None for out in buffers)


def main():
    assert not torch.cuda.is_initialized() and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(53)
    print("CPU-only:", sys.version.split()[0], "torch", torch.__version__, "source", BASE)
    print(
        "GPU boundaries: CPU HC operator references; GEMV/TP exchange and epilogue are not executed on device."
    )
    check_isolation()
    q, m, core, layer = setup()
    check_mix_quant(q, m, core, layer)
    check_build(q, m, core, layer)
    n = loop_globals()
    cases: list[dict[str, Any]] = [
        dict(b=1),
        dict(b=4),
        dict(b=4, epilogue=False),
        dict(b=4, advanced=True),
        dict(b=4, guided=True),
        dict(b=4, d2t=True),
        dict(b=4, adp=True),
        dict(b=17),
    ]
    for kw in cases:
        check_loop(n, m, **kw)
    print(
        "PASS actual linear MTP3 loop: B=1/4, eager/out, per-step 3-axis positions, unmixed carry, fallback routes"
    )
    assert not torch.cuda.is_initialized()
    print("PASS no CUDA initialized; performance, distributed kernels and model quality NOT tested")


if __name__ == "__main__":
    main()
