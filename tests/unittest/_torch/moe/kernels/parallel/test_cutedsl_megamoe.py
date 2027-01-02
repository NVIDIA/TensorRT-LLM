# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for CuTe DSL MegaMoE live rows, kernel keys and tail ordering.

These checks do not verify generated kernel numerics or GPU synchronization.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).resolve().parents[6]


def test_kernel_rule_is_the_engine_rule():
    from tensorrt_llm._torch.moe import live_rows
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.live_rows import (
        live_row_count_host,
    )

    for requests in (0, 1, 2, 3, 4, 8, 255, live_rows.MAX_REQUESTS):
        for real in sorted({0, min(1, requests), requests // 2, max(requests - 1, 0), requests}):
            word = live_rows.encode(real, requests)
            for rows in (0, 1, 3, 8, 32, 96, 1024, 8192):
                assert live_row_count_host(word, rows) == live_rows.live_row_count(word, rows), (
                    word,
                    rows,
                )
    # A word outside the rule (more real than requests) keeps every row, as the engine's does.
    word = (4 << live_rows.REQUEST_BITS) | 6
    assert live_row_count_host(word, 64) == live_rows.live_row_count(word, 64) == 64


def _blackwell_kernel(**impl_changes):
    pytest.importorskip("cutlass")
    import cutlass
    from cutlass.cute.nvgpu import OperandMajorMode

    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.api import ImplDesc, ProblemDesc
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_mega_moe_kernel import (  # noqa: E501
        BlockScaledSwapAbMegaMoeKernel,
    )
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.quant_def import CombineFormat

    shared = impl_changes.pop("shared", True)
    problem = dict(
        expert_count=16,
        intermediate_gateup_size=512,
        hidden_size=1024,
        quant_kind="nvfp4",
        a_major_mode=OperandMajorMode.K,
        b_major_mode=OperandMajorMode.K,
        combine_format=CombineFormat.parse("bf16"),
        gate_up_clamp=None,
        world_size=4,
        topk=4,
        topk_index_dtype=cutlass.Int64,
        max_tokens_per_rank=128,
        apply_topk_at_fc1=True,
    )
    if shared:
        problem.update(shared_intermediate_size=1024, shared_gate_up_clamp=None)
    impl = dict(
        mma_tiler_mnk=(256, 128, 256),
        cluster_shape_mn=(2, 1),
        use_2cta_instrs=True,
        schedule_policy=("grouped", 512),
        token_padding_block=64,
        sf_padding_block=128,
        work_id_mode="atomic_counter",
        fc2_use_bulk=False,
        epi_flag_batches=(2, 4),
        launch_cluster_count=64,
        token_in_flag_batch=1,
        token_back_mode="standalone_warps",
        reduce_topk_in_kernel=False,
    )
    impl.update(impl_changes)
    return BlockScaledSwapAbMegaMoeKernel(ProblemDesc(problem), ImplDesc(impl))


def test_shared_live_rows_keys_the_kernel():
    plain = _blackwell_kernel()
    bounded = _blackwell_kernel(shared_live_rows=True)
    assert "shared_live_rows" in type(plain).impl_desc_require()
    assert not plain.shared_live_rows and bounded.shared_live_rows
    assert bounded.name() == plain.name().replace(
        plain._shared_name_suffix(), bounded._shared_name_suffix()
    )
    assert bounded._shared_name_suffix() == plain._shared_name_suffix() + "_live_v1"
    assert bounded._shared_param_keys == plain._shared_param_keys + ("live_word",)
    with pytest.raises(ValueError, match="shared_live_rows"):
        _blackwell_kernel(shared=False, shared_live_rows=True)


# Rubin tail synchronization


_MEGA = ROOT / ("tensorrt_llm/_torch/moe/kernels/cutedsl_megamoe/kernel_src/rubin/inference/mega")
_GEN = _MEGA / "block_scaled_swap_ab_mega_moe_kernel_gen_specialized.py"
_EPI = _MEGA / "block_scaled_swap_ab_fc12_epilogue.py"


def _method(path: Path, name: str) -> ast.FunctionDef:
    class_name = "SwapABGatedActEpilogue" if path == _EPI else "BlockScaledSwapAbGenphaseMoeKernel"
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _calls(node: ast.AST, function: str) -> list[ast.Call]:
    return [
        child
        for child in ast.walk(node)
        if isinstance(child, ast.Call) and ast.unparse(child.func) == function
    ]


def test_role_join_precedes_tail_reset() -> None:
    """Guard the tail ordering: all roles join before the last arriver resets the workspace."""
    kernel = _method(_GEN, "_kernel")
    tails = [
        node
        for node in kernel.body
        if isinstance(node, ast.If) and _calls(node, "self.tail.reset_tail_space")
    ]
    assert len(tails) == 1
    tail = tails[0]
    assert ast.unparse(tail.test) == "warp_idx < len(self.epilogue_warp_ids)"
    tail_index = kernel.body.index(tail)
    joins = [
        node
        for node in kernel.body[:tail_index]
        if isinstance(node, ast.Expr) and _calls(node, "cute.arch.sync_threads")
    ]
    # This join is outside every warp-role branch, including idle/gather/TMA roles.
    assert len(joins) == 1
    gathers = _calls(kernel, "self._mainloop.run_tma_gather_b1")
    assert gathers and all(call.lineno < joins[0].lineno for call in gathers)
    resets = _calls(tail, "self.tail.reset_tail_space")
    assert resets and all(call.lineno > joins[0].lineno for call in resets)
    # The tail helper clears both workspace spans.
    helper = next(
        node
        for node in ast.walk(ast.parse((_MEGA / "genphase_tail.py").read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "reset_tail_space"
    )
    spans = {
        ast.literal_eval(call.args[0]) for call in _calls(helper, "workspace.reset_tail_space")
    }
    assert spans == {"shared", "local"}


def test_accumulator_release_elects_after_warp_sync() -> None:
    """An elected arrival must cover the loads issued by the entire warp."""
    path = ROOT / "tensorrt_llm/_torch/kernels/tmem_pipeline.py"
    release = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "release_accumulator_warp"
    )
    drain, fence, sync, election = release.body[-4:]
    assert _calls(drain, "cute.arch.fence_view_async_tmem_load")
    (fence_call,) = _calls(fence, "prims.tcgen05_fence")
    assert ast.unparse(fence_call.args[0]) == "prims.Tcgen05Fence.BEFORE_THREAD_SYNC"
    assert _calls(sync, "cute.arch.sync_warp")
    assert isinstance(election, ast.With) and _calls(election, "cute.arch.elect_one")
    assert _calls(election, "pipe.consumer_release")


@pytest.mark.parametrize("arch", ["blackwell", "rubin"])
def test_megamoe_tmem_handoffs(arch: str) -> None:
    """Check the FC1, FC2 and deduplicated FC2 paths, including early releases."""
    directory = _MEGA.parents[2] / arch / "inference/mega"
    for suffix in ("", "_dedup"):
        tree = ast.parse((directory / f"{_EPI.stem}{suffix}.py").read_text())
        events = []
        for node in sorted(
            (n for n in ast.walk(tree) if isinstance(n, ast.Call)), key=lambda n: n.lineno
        ):
            name = ast.unparse(node.func)
            if name == "prims.tcgen05_fence":
                events.append(ast.unparse(node.args[0]).split(".")[-1])
            elif name in (
                "acc_pipeline.consumer_wait",
                "acc_pipeline.consumer_release",
                "cute.arch.fence_view_async_tmem_load",
            ):
                events.append(name.split(".")[-1])
        assert "consumer_wait" in events
        if not suffix:
            assert events.count("consumer_release") >= 2
        for i, event in enumerate(events):
            if event == "consumer_release":
                assert events[i - 2 : i] == ["fence_view_async_tmem_load", "BEFORE_THREAD_SYNC"]


def test_two_cta_accumulator_scope() -> None:
    """Keep full-barrier acquires on probe hits and return the stage to the peer at cluster scope."""
    helpers = _MEGA.parents[3] / "helpers/cluster_pipeline.py"
    tree = ast.parse(helpers.read_text())
    assert not any(
        isinstance(node, ast.ImportFrom) and (node.module or "").startswith("tensorrt_llm")
        for node in ast.walk(tree)
    )
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    base = classes["_AccumulatorPipeline"]
    peer = classes["_TwoCtaUmmaPipeline"]
    assert ast.unparse(peer.bases[0]) == base.name
    base_methods = {n.name: n for n in base.body if isinstance(n, ast.FunctionDef)}
    peer_methods = {n.name: n for n in peer.body if isinstance(n, ast.FunctionDef)}
    for methods in (base_methods, peer_methods):
        assert "consumer_try_wait" not in methods
        assert "AFTER_THREAD_SYNC" in ast.unparse(methods["producer_acquire"].body[-1])
    assert "consumer_wait" not in peer_methods
    wait = base_methods["consumer_wait"]
    assert _calls(wait.body[-2], "super().consumer_wait")
    assert "AFTER_THREAD_SYNC" in ast.unparse(wait.body[-1])
    (arrive,) = _calls(peer_methods["consumer_release"], "cute.arch.mbarrier_arrive")
    assert any(
        kw.arg == "scope" and ast.unparse(kw.value).endswith(".CLUSTER") for kw in arrive.keywords
    )


def test_shared_accumulator_handoffs() -> None:
    """Guard both helper entry points and check their use in the kernel call sites."""
    root = ROOT / "tensorrt_llm/_torch"
    tree = ast.parse((root / "kernels/tmem_pipeline.py").read_text())
    pipe = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AccumulatorPipeline"
    )
    methods = {n.name: n for n in pipe.body if isinstance(n, ast.FunctionDef)}
    for method in ("consumer_wait", "producer_acquire"):
        wait, fence = methods[method].body[-2:]
        assert _calls(wait, f"super().{method}")
        assert "AFTER_THREAD_SYNC" in ast.unparse(fence)
    release = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "release_accumulator"
    )
    drain, fence, arrive = release.body[-3:]
    assert _calls(drain, "cute.arch.fence_view_async_tmem_load")
    assert "BEFORE_THREAD_SYNC" in ast.unparse(fence)
    assert _calls(arrive, "pipe.consumer_release")

    checked = set()
    for path in root.rglob("*.py"):
        source = path.read_text()
        if "tmem_pipeline import" not in source or "consumer_wait(" not in source:
            continue
        tree = ast.parse(source)
        calls = sorted(
            (n for n in ast.walk(tree) if isinstance(n, ast.Call)), key=lambda n: n.lineno
        )
        names = [ast.unparse(call.func) for call in calls]
        releases = {
            ast.unparse(call.args[0])
            for call, name in zip(calls, names, strict=True)
            if name in ("release_accumulator", "release_accumulator_warp")
        }
        for i, name in enumerate(names):
            obj, _, op = name.rpartition(".")
            if obj not in ("acc_pipeline", "acc_pipe", "fc2_acc_pipeline"):
                continue
            if op in ("producer_acquire", "consumer_wait"):
                checked.add(path.name)
                if op == "consumer_wait":
                    assert obj in releases or f"{obj}.consumer_release" in names, path
                if "make_accumulator_pipeline" in names:
                    continue
                fence = i + 1
                if path.parent.name == "blockwise_gemm":
                    if "rubin" in path.parts:
                        # Paired CTAs skip probes and take the fenced cluster wait.
                        assert "acc_pipeline = cluster_pipeline(acc_pipeline)" in source
                        assert "if self.use_2cta_instrs: return cutlass.Boolean(False)" in " ".join(
                            source.split()
                        )
                        assert f"{obj}.consumer_try_wait" not in names
                        assert f"{obj}.producer_try_acquire" not in names
                        assert (
                            ast.unparse(calls[fence])
                            == "cutlass.const_expr(not self.use_2cta_instrs)"
                        )
                        fence += 1
                    elif op == "producer_acquire":
                        # One fence orders both the accumulator and the operand wait.
                        assert names[fence : fence + 2] == [
                            "tiled_mma.set",
                            "ab_pipeline.consumer_wait",
                        ]
                        fence += 2
                assert "AFTER_THREAD_SYNC" in ast.unparse(calls[fence]), path
            elif op == "consumer_release":
                assert "BEFORE_THREAD_SYNC" in ast.unparse(calls[i - 3]), path
                assert names[i - 2 : i] == ["cute.arch.sync_warp", "cute.arch.elect_one"], path
    assert {"fc1.py", "fc2.py", "blockwise_gemm.py", "dense_gemm_persistent.py"} <= checked


@pytest.mark.parametrize(
    "kernel, acquires",
    [
        ("moe/moe_prefill_router_partials", 2),
        ("moe/moe_decode_router_partials", 1),
        ("gemm/moe_prefill_shared", 2),
        ("gemm/moe_prefill_shared_splitk", 1),
        ("gemm/_projection_tcgen05_template", 1),
    ],
)
def test_glm_accumulator_handoffs(kernel: str, acquires: int) -> None:
    """These direct TCGEN05 users bypass the shared accumulator pipeline."""
    glm = ROOT / "tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4"
    tree = ast.parse((glm / f"kernels/{kernel}.py").read_text())
    fences = sorted(_calls(tree, "prims.tcgen05_fence"), key=lambda n: n.lineno)
    assert [ast.unparse(call.args[0]).split(".")[-1] for call in fences] == [
        *(["AFTER_THREAD_SYNC"] * acquires),
        "BEFORE_THREAD_SYNC",
    ]
    (load,) = _calls(tree, "prims.tcgen05_ld")
    (drain,) = _calls(tree, "prims.tcgen05_wait")
    assert fences[-2].lineno < load.lineno < drain.lineno < fences[-1].lineno
