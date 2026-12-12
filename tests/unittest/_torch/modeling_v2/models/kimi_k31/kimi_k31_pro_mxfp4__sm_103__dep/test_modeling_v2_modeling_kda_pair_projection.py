# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the KDA Q/K/V/gate projection across a group of attention-DP ranks against each owner's full GEMM.

Run the MPI-spawning tests with ``mpirun -n 1`` outside the Slurm/PMIx environment.
"""

import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

__extra_import_path__ = ["..", "../ops/ssm"]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    on_sm,
    pickle_by_value,
    run_per_rank,
)
from _rubin_kda_verify_inputs import MUTATED, clone_mutated, kda_verify_args  # noqa: E402

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip(
        "the low-M kernels and the group exchange are CuTe DSL kernels", allow_module_level=True
    )

pickle_by_value(__name__)
pickle_by_value("_kda_ops_util")
pickle_by_value("_rubin_kda_verify_inputs")

_MODELING = (
    "tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__dep.modeling"
)
_HIDDEN, _PROJ = 7168, 12288

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    on_sm(103, reason="the DEP16 plan is certified on sm_103"),
]


def test_projection_workspace_size_by_role_and_layout() -> None:
    modeling = importlib.import_module(_MODELING)
    for role, world, size in (
        ("context", 16, 2),
        ("generation", 16, 2),
        ("generation", 16, 4),
        (None, 16, 2),
        ("context", 8, 2),
        ("context", 32, 2),
    ):
        group = SimpleNamespace(world_size=world, tp_size=size, tp_rank=0)
        with (
            patch.object(modeling, "disagg_role", return_value=role),
            patch.object(modeling, "group_workspace") as workspace,
        ):
            modeling._K31KdaProjectionGroup(group)
        if role == "context" and world == 16 and size == 2:
            workspace.assert_called_once_with(group, 96 << 20)
        else:
            workspace.assert_called_once_with(group)


def _weights(seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(4 * _PROJ, _HIDDEN, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)


def _half(w: torch.Tensor, r: int):
    """Pair rank r's half of ``w`` and its full-width view (the half followed by zeros), as the target pools them."""
    half = _PROJ // 2
    pool = torch.zeros(2 * 4 * half, _HIDDEN, dtype=w.dtype, device=w.device)
    pool[: 4 * half] = torch.cat(
        [w[s * _PROJ + r * half : s * _PROJ + (r + 1) * half] for s in range(4)]
    )
    return pool[: 4 * half], pool


def _rows(n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(n, _HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)


def _full(modeling, x: torch.Tensor, w: torch.Tensor, generation: bool, plan) -> torch.Tensor:
    """What a rank projects alone: the plan's GEMM for a generation part, cuBLAS for a context part."""
    if generation:
        return modeling.k31_low_m_linear(x, w, plan, True)
    return F.linear(x.unsqueeze(0), w).squeeze(0)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))


def test_kda_projection_group_selection_regimes() -> None:
    from tensorrt_llm.mapping import Mapping

    modeling = importlib.import_module(_MODELING)
    dep16 = Mapping(world_size=16, rank=0, gpus_per_node=4, tp_size=16, enable_attention_dp=True)
    dep32 = Mapping(world_size=32, rank=0, gpus_per_node=4, tp_size=32, enable_attention_dp=True)

    with patch.dict(os.environ, {"TRTLLM_DISAGG_ROLE": "generation"}, clear=False):
        os.environ.pop("TRTLLM_K31_KDA_GROUP_SIZE", None)
        # 8-way on DEP32 low batch
        assert modeling._k31_kda_projection_group(dep32, 8, 5).tp_size == 8
        assert modeling._k31_kda_projection_group(dep32, 8, 7).tp_size == 8
        # 4-way capped at B <= 20 and M <= 120
        assert modeling._k31_kda_projection_group(dep32, 16, 5).tp_size == 4
        assert modeling._k31_kda_projection_group(dep32, 18, 5).tp_size == 4
        assert modeling._k31_kda_projection_group(dep32, 20, 5).tp_size == 4
        assert modeling._k31_kda_projection_group(dep16, 15, 7).tp_size == 4
        assert modeling._k31_kda_projection_group(dep16, 20, 4).tp_size == 4
        # 2-way for M = 121..209 or B > 20 with M < 210
        assert modeling._k31_kda_projection_group(dep16, 16, 7).tp_size == 2
        assert modeling._k31_kda_projection_group(dep32, 20, 7).tp_size == 2
        assert modeling._k31_kda_projection_group(dep16, 21, 4).tp_size == 2
        assert modeling._k31_kda_projection_group(dep16, 32, 4).tp_size == 2
        assert modeling._k31_kda_projection_group(dep16, 34, 5).tp_size == 2
        assert modeling._k31_kda_projection_group(dep16, 26, 7).tp_size == 2
        # 1-way local full-width for M >= 210
        assert modeling._k31_kda_projection_group(dep16, 35, 5).tp_size == 1
        assert modeling._k31_kda_projection_group(dep16, 40, 5).tp_size == 1
        assert modeling._k31_kda_projection_group(dep16, 60, 5).tp_size == 1
        assert modeling._k31_kda_projection_group(dep16, 60, 7).tp_size == 1
        assert modeling._k31_kda_projection_group(dep16, 27, 7).tp_size == 1
        assert modeling._k31_kda_projection_group(dep16, 32, 7).tp_size == 1
        assert modeling._k31_kda_projection_group(dep16, 210, None).tp_size == 1

    with patch.dict(os.environ, {"TRTLLM_DISAGG_ROLE": "context"}, clear=False):
        assert modeling._k31_kda_projection_group(dep16, 60, 5).tp_size == 2
        assert modeling._k31_kda_projection_group(dep16, 32, 4).tp_size == 2


def test_adp_exchange_ready_guard_blocks_unprepared_tray_head_logits() -> None:
    modeling = importlib.import_module(_MODELING)
    worker = modeling.K31DFlashWorker.__new__(modeling.K31DFlashWorker)
    worker._k31_tray_head_group = None
    worker._k31_adp_enabled = lambda: True
    worker.mapping = SimpleNamespace(tp_size=16, tp_rank=0)
    worker.guided_decoder = None
    worker._vocab_parallel = None
    worker._k31_adp_exchange_ready = False
    assert (
        worker._k31_tray_head_logits(
            hidden=None, head=None, processor=None, draft=None, spec=None, width=6
        )
        is None
    )


def _rank_projection(
    cases: tuple, world: int, max_batch_size: int = 20, num_drafts: int = 4, dep16: bool = False
) -> dict:
    import tensorrt_llm
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    modeling = importlib.import_module(_MODELING)
    layout_size = 16 if dep16 else world
    mapping = Mapping(
        world_size=layout_size,
        rank=rank,
        gpus_per_node=4,
        tp_size=layout_size,
        enable_attention_dp=True,
    )
    with patch.dict(os.environ, {"TRTLLM_DISAGG_ROLE": "generation"}):
        selected = modeling._k31_kda_projection_group(mapping, max_batch_size, num_drafts)
        if dep16:
            # This MPI pool contains the first complete physical tray of the selected DEP16 layout.
            assert list(selected.tp_group) == list(range(world)) and selected.tp_rank == rank
            selected = Mapping(world_size=world, rank=rank, gpus_per_node=4, tp_size=world)
        group = modeling._K31KdaProjectionGroup(selected)
        assert modeling._k31_kda_projection_group(mapping, 33, 4).tp_size == 2
        assert modeling._k31_kda_projection_group(mapping, 32, 7).tp_size == 1
        assert modeling._k31_kda_projection_group(mapping, 60, 5).tp_size == 1
        assert modeling._k31_kda_projection_group(mapping, 16, 7).tp_size == 2
        for limit in (13, 14, 15):
            assert modeling._k31_kda_projection_group(mapping, limit, 7).tp_size == (
                4 if (dep16 or world % 4 == 0) else 2
            )
    with patch.dict(os.environ, {"TRTLLM_DISAGG_ROLE": "context"}):
        assert modeling._k31_kda_projection_group(mapping, 32, 4).tp_size == 2
        assert modeling._k31_kda_projection_group(mapping, 12, 7).tp_size == 2
    assert group.size == world
    group.first_layer = 0
    plan = modeling.k31_low_m_plan(16, True)
    w = _weights(11)
    width = _PROJ // world
    shard, wide = group.weight_shard(4 * width, w, num_layers=1, weight_first=dep16)
    if dep16:
        assert group._weight_first_projection is not None and shard.data_ptr() == wide.data_ptr()
    shard.copy_(w.view(4, world, width, _HIDDEN)[:, rank].reshape_as(shard))
    results = []
    with torch.inference_mode():
        for generation, rows in cases:
            x = _rows(rows[rank], 100 + rank)
            kinds = modeling._k31_kda_projection_kinds(plan, rows, 4 * _PROJ, _HIDDEN, generation)
            meta = SimpleNamespace(num_ctx_tokens=0 if generation else len(x), num_tokens=len(x))
            counts = group.step_counts(meta, 0)
            out = group.project(x, rows, shard, wide, kinds, not generation)
            expected_counts = tuple((0, n) if generation else (n, 0) for n in rows)
            ref = _full(modeling, x, w, generation, plan)
            results.append(dict(counts=counts == expected_counts, equal=_same(out, ref)))
    return dict(rank=rank, results=results)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two GPUs of a tray")
@pytest.mark.gpu2
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_pair_projection_end_to_end(mpi_pool_executor) -> None:
    results = run_per_rank(mpi_pool_executor, _rank_projection, ((True, (5, 20)),), 2, world=2)
    assert all(row["counts"] and row["equal"] for rank in results for row in rank["results"]), (
        results
    )


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="four GPUs of a tray")
@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_tray_projection_end_to_end(mpi_pool_executor) -> None:
    cases = (
        (True, (75, 75, 75, 75)),
        (True, (0, 5, 20, 40)),
        (False, (0, 5, 39, 90)),
    )
    results = run_per_rank(mpi_pool_executor, _rank_projection, cases, 4, world=4)
    assert all(row["counts"] and row["equal"] for rank in results for row in rank["results"]), (
        results
    )


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="four GPUs of a tray")
@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_tray_projection_seven_drafts(mpi_pool_executor) -> None:
    cases = ((True, (56, 56, 56, 56)), (True, (8, 0, 32, 96)))
    results = run_per_rank(mpi_pool_executor, _rank_projection, cases, 4, 12, 7, world=4)
    assert all(row["counts"] and row["equal"] for rank in results for row in rank["results"])


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="four GPUs of a tray")
@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_width_eight_weight_first_tray_projection(mpi_pool_executor) -> None:
    cases = (
        (True, (104,) * 4),
        (True, (120,) * 4),
        (True, (104, 0, 112, 120)),
        (False, (104, 112, 120, 0)),
    )
    results = run_per_rank(mpi_pool_executor, _rank_projection, cases, 4, 15, 7, True, world=4)
    assert all(row["counts"] and row["equal"] for rank in results for row in rank["results"])


@pytest.mark.parametrize("rows", [(8192, 8159), (1023, 1024), (0, 4096)])
@torch.inference_mode()
def test_context_projection_into_interleaved_rows(rows) -> None:
    modeling = importlib.import_module(_MODELING)
    weight = _weights(11)
    half, wide = _half(weight, 1)
    x = _rows(2 * max(rows), 23)
    result = modeling._k31_kda_project_shard(x, half, wide, (None, None), rows, True)
    assert result.is_contiguous()
    for rank, count in enumerate(rows):
        if count:
            own = x[rank : 2 * count : 2].contiguous()
            expected = F.linear(own, weight).view(count, 4, _PROJ)[:, :, _PROJ // 2 :]
            actual = result[rank : 2 * count : 2].view(count, 4, _PROJ // 2)
            assert _same(actual, expected)


@torch.inference_mode()
def test_local_1way_kda_projection_parity_and_cuda_graph() -> None:
    from tensorrt_llm.mapping import Mapping

    modeling = importlib.import_module(_MODELING)
    mapping = Mapping(world_size=16, rank=0, gpus_per_node=4, tp_size=16, enable_attention_dp=True)
    cfg = SimpleNamespace(
        hidden_size=_HIDDEN,
        linear_attn_config={
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "kda_layers": [1],
        },
        rms_norm_eps=1e-6,
    )
    with patch.dict(os.environ, {"TRTLLM_DISAGG_ROLE": "generation"}, clear=False):
        os.environ.pop("TRTLLM_K31_KDA_GROUP_SIZE", None)
        layer = modeling.K31KDALinearAttention(
            cfg,
            layer_idx=1,
            mapping=mapping,
            extra_attrs={},
            max_batch_size=60,
            num_drafts=5,
        ).to("cuda")
    assert layer._k31_projection_mapping is None
    w = _weights(19)
    for idx, mod in enumerate((layer.q_proj, layer.k_proj, layer.v_proj, layer.g_proj)):
        mod.weight.data.copy_(w[idx * _PROJ : (idx + 1) * _PROJ])
    layer.finalize_decode_weights()
    assert layer._k31_projection_group is None
    assert tuple(layer._qkvg_proj_weight.shape) == (4 * _PROJ, _HIDDEN)

    plan = modeling.k31_low_m_plan(16, True)
    for m in (16, 48, 240, 360, 480):
        x = _rows(m, 300 + m)
        actual = layer._k31_group_qkvg(x, generation=True)
        expected = _full(modeling, x, w, True, plan)
        assert _same(actual, expected), f"1-way KDA mismatch at M={m}"

    # Verify CUDA-graph capture and replay on the 1-way local path (no Lamport comm).
    x_cap = _rows(360, 777)
    out_buf = torch.empty((360, 4 * _PROJ), dtype=torch.bfloat16, device="cuda")
    out_buf.copy_(layer._k31_group_qkvg(x_cap, generation=True))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf.copy_(layer._k31_group_qkvg(x_cap, generation=True))
    out_buf.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert _same(out_buf, _full(modeling, x_cap, w, True, plan))


@torch.no_grad()
def _rank_verify_replay(checkpoint: str):
    import json

    from mpi4py import MPI
    from safetensors import safe_open

    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
    from tensorrt_llm.mapping import Mapping

    rank = MPI.COMM_WORLD.Get_rank()
    torch.cuda.set_device(rank)
    model_dir = Path(checkpoint)
    modeling = importlib.import_module(_MODELING)
    cfg = SimpleNamespace(**json.loads((model_dir / "config.json").read_text())["text_config"])
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "language_model.model.layers.1.self_attn."
    mapping = Mapping(
        world_size=32, rank=rank, gpus_per_node=4, tp_size=32, enable_attention_dp=True
    )
    batch, steps, pool = 16, 6, 19
    rows = batch * steps
    args = kda_verify_args(batch, 96, steps - 1, pool, seed=109 + rank, state_layer_view=True)
    x = torch.empty((rows, 7168), device="cuda", dtype=torch.bfloat16)
    graphs, outputs, params = [], [], []
    with (
        with_multi_stream(True),
        safe_open(model_dir / index[prefix + "A_log"], framework="pt") as source,
    ):
        for size in (1, 4):
            with (
                patch.dict(
                    os.environ,
                    {"TRTLLM_DISAGG_ROLE": "generation", "TRTLLM_K31_KDA_GROUP_SIZE": str(size)},
                ),
                torch.device("cuda"),
            ):
                layer = modeling.K31KDALinearAttention(
                    cfg, 1, mapping, torch.cuda.Stream(), max_batch_size=batch, num_drafts=steps - 1
                )
                if size == 4:
                    selected = layer._k31_projection_mapping
                    assert list(selected.tp_group) == list(range(4))
                    # Run the selected logical DEP32 subgroup on the four physical peers of this test.
                    layer._k31_projection_mapping = Mapping(
                        world_size=4, rank=rank, tp_size=4, gpus_per_node=4
                    )
                for name, param in layer.named_parameters():
                    src = source.get_tensor(prefix + name)
                    if name == "A_log":
                        assert not src[param.numel() :].count_nonzero()
                        src = src[: param.numel()]
                    param.copy_(src)
                layer.finalize_decode_weights()
                a = clone_mutated(args)
                cache = SimpleNamespace(
                    temporal=a["recurrent_state"],
                    conv=x.new_empty((pool, 3 * 12288, 3)),
                    has_kda_replay_caches=True,
                    prev_num_accepted_tokens=a["num_accepted_tokens"],
                    **{"kda_conv_" + k: a["cs_" + k] for k in ("q", "k", "v")},
                    **{"kda_" + k: a[k] for k in ("k_cache", "g_cache", "v_cache", "beta_cache")},
                )
                md = SimpleNamespace(
                    num_contexts=0,
                    num_ctx_tokens=0,
                    num_tokens=rows,
                    is_cuda_graph=True,
                    all_rank_num_tokens=[rows] * 4,
                    seq_lens=torch.ones(batch, dtype=torch.int32),
                    mamba_metadata=SimpleNamespace(
                        state_indices=a["ssm_state_indices"],
                        generation_state_indices=a["ssm_state_indices"],
                        query_start_loc_long=torch.zeros(1, dtype=torch.int64),
                    ),
                    kv_cache_manager=SimpleNamespace(mamba_layer_cache=lambda _: cache),
                )
                x.normal_()
                layer(x, md)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = layer(x, md)
                graphs.append(graph)
                outputs.append(output)
                params.append((a, layer, md, cache))
        unused = sorted(set(range(pool)) - set(args["ssm_state_indices"].tolist()))
        for seed in (917, 1523):
            gen = torch.Generator(device="cuda").manual_seed(seed + rank)
            x.normal_(generator=gen)
            args["recurrent_state"].normal_(generator=gen)
            for graph, (a, _, _, _) in zip(graphs, params, strict=True):
                for name in MUTATED:
                    a[name].copy_(args[name])
                graph.replay()
            torch.cuda.synchronize()
            same = torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16))
            for name in MUTATED:
                t0, t1 = params[0][0][name], params[1][0][name]
                dtype = torch.int32 if t0.dtype == torch.float32 else torch.int16
                same = same and torch.equal(t0.view(dtype), t1.view(dtype))
                same = same and torch.equal(t1[unused].view(dtype), args[name][unused].view(dtype))
            assert all(MPI.COMM_WORLD.allgather(same))
    return {"rank": rank}


@on_sm(103, gpus=4)
@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_dep32_group4_verify_graph_state(mpi_pool_executor):
    model_dir = Path(os.environ.get("LLM_MODELS_ROOT", ""))
    if not (model_dir / "model.safetensors.index.json").is_file():
        model_dir = model_dir / "Kimi-K3.1-Pro"
    if not (model_dir / "model.safetensors.index.json").is_file():
        pytest.skip("requires the official Kimi K3.1 Pro MXFP4 checkpoint")
    run_per_rank(mpi_pool_executor, _rank_verify_replay, str(model_dir), world=4)
