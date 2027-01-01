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
"""Multi-GPU integration tests for VisualGen LPIPS quality checks."""

import glob
import os
import sys
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from defs.examples.visual_gen.visual_gen_test_utils import (
    WAN22_LPIPS_FRAME_RATE,
    WAN22_LPIPS_GUIDANCE_SCALE,
    WAN22_LPIPS_HEIGHT,
    WAN22_LPIPS_NEGATIVE_PROMPT,
    WAN22_LPIPS_NUM_FRAMES,
    WAN22_LPIPS_NUM_INFERENCE_STEPS,
    WAN22_LPIPS_PROMPT,
    WAN22_LPIPS_SEED,
    WAN22_LPIPS_WIDTH,
    _assert_lpips_below_threshold,
    _golden_media_path,
    _lpips_model_path,
    _run_lpips_eval,
    _run_wan_lpips_pipeline,
    _save_lpips_video_mp4,
)
from test_common.llm_data import get_checkpoint


def _parallel_config(**kwargs):
    # Imported lazily so that mp.spawn child processes resolve tensorrt_llm only after
    # _distributed_worker has prepended the installed-wheel location to sys.path. A
    # module-level tensorrt_llm import would run during the child's module re-import
    # (before sys.path is fixed) and resolve to the bindings-less source tree.
    from tensorrt_llm.visual_gen.args import ParallelConfig

    return ParallelConfig(**kwargs)


# Primary gate: within-build parallelism check. The invariant these tests
# protect is "parallelism does not change the output", so every variant is
# scored against a fully-eager single-GPU reference generated in this test
# session at the current build (wan22_within_build_reference fixture). Both
# sides of that comparison shift together under benign whole-build numerics
# changes -- e.g. PR #17693 moved GELU onto the cuBLASLt fp32 accumulator and
# shifted the entire bf16 rounding trajectory, stepping the frozen-golden
# score of [attn2d_2x2] 0.2243 -> 0.2795 (nvbug 6655990) with no quality
# change -- so this gate fails only when parallelism itself changes the
# output relative to the same build's single-GPU run.
#
# Calibration (4xB200, nvbug 6655990 repro workspace; rc24 image +- the
# #17693 mlp.py hunks, torch 2.12.0a0+...nv26.05) showed the within-build
# scores are bimodal, so each variant carries its class threshold:
#   * EXACT class -- CFG splitting, Ulysses head repartition, and the attn2d
#     head-dim split reproduce the single-GPU output bit-exactly (LPIPS
#     0.000000 measured for ulysses4, cfg2_ulysses2 and
#     cfg2_ulysses2_attn2d_2x1; GEMM rows and attention heads are
#     reduction-order invariant under these decompositions). 0.05 keeps
#     margin for codec jitter while any real defect lands at 0.2+.
#   * REDUCTION-REORDERING class -- TP-split GEMMs (allreduce) and the
#     attn2d sequence-KV split change floating-point reduction order; the
#     one-ULP seed amplifies over the denoising steps to a saturation band
#     (measured: tp2-family 0.2098, attn2d_2x2-family 0.2597, tp3 0.2618;
#     stable composition -- cfg/ulysses/attn2d-head add exactly 0 on top).
#     0.30 gives ~0.04 headroom over the measured worst case; genuinely
#     broken output (wrong seed control run) measures far above it.
WAN_MULTI_GPU_EXACT_WITHIN_BUILD_LPIPS_THRESHOLD = 0.05
WAN_MULTI_GPU_REORDERED_WITHIN_BUILD_LPIPS_THRESHOLD = 0.30
# Backstop gate: loose catastrophic-quality bound vs the frozen golden. The
# frozen golden drifts away from the current trajectory whenever bf16
# numerics legitimately change (even the single-GPU fully-eager run -- the
# golden's own configuration -- measures 0.2223 against it on the current
# trajectory), so this bound intentionally has large headroom and exists
# only to catch outputs that are far from everything.
WAN_MULTI_GPU_GOLDEN_BACKSTOP_LPIPS_THRESHOLD = 0.32
WAN22_MULTI_GPU_LPIPS_ATTENTION_BACKEND = "FA4"
WAN22_MULTI_GPU_LPIPS_GOLDEN_VIDEO = "wan22_t2v_fa4_fully_eager_lpips_golden_video.mp4"
# (variant name, parallel kwargs, within-build LPIPS bound) -- pick the bound
# per the class rationale above when adding a variant.
WAN22_LPIPS_MULTI_GPU_VARIANTS = [
    ("ulysses4", {"ulysses_size": 4}, WAN_MULTI_GPU_EXACT_WITHIN_BUILD_LPIPS_THRESHOLD),
    (
        "cfg2_ulysses2",
        {"cfg_size": 2, "ulysses_size": 2},
        WAN_MULTI_GPU_EXACT_WITHIN_BUILD_LPIPS_THRESHOLD,
    ),
    (
        "attn2d_2x2",
        {"attn2d_size": (2, 2)},
        WAN_MULTI_GPU_REORDERED_WITHIN_BUILD_LPIPS_THRESHOLD,
    ),
    (
        "cfg2_ulysses2_attn2d_2x1",
        {"cfg_size": 2, "ulysses_size": 2, "attn2d_size": (2, 1)},
        WAN_MULTI_GPU_EXACT_WITHIN_BUILD_LPIPS_THRESHOLD,
    ),
    (
        "attn2d_2x2_ulysses2",
        {"attn2d_size": (2, 2), "ulysses_size": 2},
        WAN_MULTI_GPU_REORDERED_WITHIN_BUILD_LPIPS_THRESHOLD,
    ),
]

WAN22_LPIPS_TP_VARIANTS = [
    ("tp2", {"tp_size": 2}, WAN_MULTI_GPU_REORDERED_WITHIN_BUILD_LPIPS_THRESHOLD),
    ("tp3", {"tp_size": 3}, WAN_MULTI_GPU_REORDERED_WITHIN_BUILD_LPIPS_THRESHOLD),
    (
        "cfg2_tp2",
        {"cfg_size": 2, "tp_size": 2},
        WAN_MULTI_GPU_REORDERED_WITHIN_BUILD_LPIPS_THRESHOLD,
    ),
    (
        "tp2_ulysses2",
        {"tp_size": 2, "ulysses_size": 2},
        WAN_MULTI_GPU_REORDERED_WITHIN_BUILD_LPIPS_THRESHOLD,
    ),
    (
        "tp2_attn2d_2x1",
        {"tp_size": 2, "attn2d_size": (2, 1)},
        WAN_MULTI_GPU_REORDERED_WITHIN_BUILD_LPIPS_THRESHOLD,
    ),
    # Token-sharded TP: bitwise equal to all-reduce TP at TP2; the worker asserts it engaged.
    (
        "cfg2_tp2_ts",
        {"cfg_size": 2, "tp_size": 2, "tp_layout": "token_sharded"},
        WAN_MULTI_GPU_REORDERED_WITHIN_BUILD_LPIPS_THRESHOLD,
    ),
]


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


# =============================================================================
# Distributed helpers (mirrors unittest multi_gpu harness)
# =============================================================================


def init_distributed_worker(rank: int, world_size: int, backend: str = "nccl", port: int = 29500):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["TLLM_DISABLE_MPI"] = "1"
    torch.cuda.set_device(rank % torch.cuda.device_count())
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def _validated_tllm_site(site_dir):
    """Return the realpath of ``site_dir`` after verifying it holds the installed wheel.

    The spawn workers rely on this directory to import tensorrt_llm with compiled
    bindings; accepting an arbitrary path would let the import silently fall through
    to the bindings-less source tree, so reject anything that does not contain the
    package plus its compiled bindings extension.
    """
    resolved = os.path.realpath(site_dir) if site_dir else ""
    package_init = os.path.join(resolved, "tensorrt_llm", "__init__.py")
    bindings = glob.glob(os.path.join(resolved, "tensorrt_llm", "bindings*.so")) + glob.glob(
        os.path.join(resolved, "tensorrt_llm", "bindings", "*.so")
    )
    if not (resolved and os.path.isfile(package_init) and bindings):
        raise RuntimeError(
            f"tllm_site={site_dir!r} does not contain an installed tensorrt_llm package "
            "with compiled bindings; spawn workers would import the bindings-less "
            "source tree instead of the wheel."
        )
    return resolved


def _distributed_worker(rank, world_size, backend, test_fn, port, kwargs, tllm_site):
    # mp.spawn starts a fresh interpreter whose sys.path (set up by the integration
    # `defs` harness) puts the source checkout ahead of the installed wheel, so a bare
    # `import tensorrt_llm` would resolve to the bindings-less source tree and crash the
    # worker. Prepend the parent's installed-package location so the child imports
    # tensorrt_llm (with compiled bindings) from the wheel before any such import.
    tllm_site = _validated_tllm_site(tllm_site)
    sys.path[:] = [path for path in sys.path if os.path.realpath(path) != tllm_site]
    sys.path.insert(0, tllm_site)
    try:
        init_distributed_worker(rank, world_size, backend, port)
        test_fn(rank, world_size, **kwargs)
    except Exception as e:
        print(f"Rank {rank} failed with error: {e}")
        raise
    finally:
        cleanup_distributed()


def run_test_in_distributed(world_size: int, test_fn: Callable, use_cuda: bool = True, **kwargs):
    import tensorrt_llm.bindings as tllm_bindings
    from tensorrt_llm._utils import get_free_port

    if use_cuda and torch.cuda.device_count() < world_size:
        pytest.skip(f"Test requires {world_size} GPUs, only {torch.cuda.device_count()} available")
    backend = "nccl" if use_cuda else "gloo"
    port = get_free_port()
    # Directory containing the installed tensorrt_llm package (i.e. site-packages),
    # passed to spawn workers so they prepend it to sys.path and import the wheel with
    # compiled bindings instead of the source-tree package. Validated here as well so a
    # bad environment fails before any worker is spawned.
    tllm_site = _validated_tllm_site(
        os.path.dirname(os.path.dirname(os.path.abspath(tllm_bindings.__file__)))
    )
    mp.spawn(
        _distributed_worker,
        args=(world_size, backend, test_fn, port, kwargs, tllm_site),
        nprocs=world_size,
        join=True,
    )


def _skip_if_insufficient_gpus_for_parallel(parallel):
    parallel_cfg = _parallel_config(**parallel)
    required = parallel_cfg.n_workers
    available = torch.cuda.device_count()
    if available < required:
        pytest.skip(
            f"Insufficient GPUs for parallel={parallel}: requires {required}, available {available}"
        )


def _wan22_reference_media_worker(rank, kwargs, tllm_site):
    # mp.spawn target: generate the fully-eager single-GPU reference in a child
    # process so the pytest parent stays CUDA-free for the distributed spawns.
    # Applies the same installed-wheel sys.path fix as _distributed_worker; no
    # torch.distributed init — this is the plain single-GPU pipeline path.
    tllm_site = _validated_tllm_site(tllm_site)
    sys.path[:] = [path for path in sys.path if os.path.realpath(path) != tllm_site]
    sys.path.insert(0, tllm_site)
    torch.cuda.set_device(0)
    video = _run_wan_lpips_pipeline(
        kwargs["model_path"],
        WAN22_LPIPS_PROMPT,
        WAN22_LPIPS_NEGATIVE_PROMPT,
        WAN22_LPIPS_HEIGHT,
        WAN22_LPIPS_WIDTH,
        WAN22_LPIPS_NUM_FRAMES,
        WAN22_LPIPS_NUM_INFERENCE_STEPS,
        WAN22_LPIPS_GUIDANCE_SCALE,
        WAN22_LPIPS_SEED,
        attention_backend=kwargs["attention_backend"],
        parallel=None,
        fully_eager=True,
    )
    assert video is not None, "Single-GPU within-build reference run produced no video"
    _save_lpips_video_mp4(video, kwargs["reference_path"], frame_rate=WAN22_LPIPS_FRAME_RATE)


def _wan22_within_build_reference(
    tmp_path_factory: pytest.TempPathFactory, attention_backend: str
) -> Path:
    """Generate a fully-eager single-GPU Wan2.2 reference at the current build.

    Scoring a matching-backend variant against this reference
    (instead of only the frozen golden) isolates the parallelism invariant
    from whole-build numerics drift: both sides of the comparison shift
    together when bf16 numerics legitimately change (nvbug 6655990).
    """
    if torch.cuda.device_count() < 1:
        pytest.skip("Within-build reference generation requires a GPU")

    import tensorrt_llm.bindings as tllm_bindings

    model_path = get_checkpoint("Wan2.2-T2V-A14B-Diffusers")
    tllm_site = _validated_tllm_site(
        os.path.dirname(os.path.dirname(os.path.abspath(tllm_bindings.__file__)))
    )
    reference_path = (
        tmp_path_factory.mktemp("wan22_within_build_ref")
        / f"wan22_t2v_{attention_backend.lower()}_fully_eager_within_build_reference.mp4"
    )
    mp.spawn(
        _wan22_reference_media_worker,
        args=(
            {
                "model_path": model_path,
                "reference_path": str(reference_path),
                "attention_backend": attention_backend,
            },
            tllm_site,
        ),
        nprocs=1,
        join=True,
    )
    assert reference_path.is_file(), f"Reference generation did not produce {reference_path}"
    return reference_path


@pytest.fixture(scope="session")
def wan22_within_build_reference(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Share one FA4 reference across the existing multi-GPU and TP tests."""
    return _wan22_within_build_reference(tmp_path_factory, WAN22_MULTI_GPU_LPIPS_ATTENTION_BACKEND)


@pytest.fixture(scope="session")
def wan22_vanilla_within_build_reference(
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Use the same Vanilla backend as the head-group CE quality test."""
    if torch.cuda.device_count() < 4:
        pytest.skip("Head-group CE quality comparison requires four GPUs")
    return _wan22_within_build_reference(tmp_path_factory, "VANILLA")


def _wan22_lpips_distributed_worker(rank: int, world_size: int, **kwargs) -> None:
    parallel = kwargs["parallel"]
    _parallel_config(**parallel).validate_world_size(world_size)

    # The CE quality arm must actually complete an exchange on every worker.
    # This helper loads with skip_warmup=True, so finish() here runs during generation.
    use_ce = parallel.get("ulysses_head_plan") is not None
    ce_completed = False
    if use_ce:
        from tensorrt_llm._torch.visual_gen.ulysses_ce_context import HeadChunkedUlysses

        original_finish = HeadChunkedUlysses.finish

        def record_finish(exchange: HeadChunkedUlysses, *, capturing: bool) -> None:
            nonlocal ce_completed
            original_finish(exchange, capturing=capturing)
            ce_completed = True

        finish_patch = patch.object(HeadChunkedUlysses, "finish", record_finish)
    else:
        finish_patch = nullcontext()

    with finish_patch:
        generated_video = _run_wan_lpips_pipeline(
            kwargs["model_path"],
            kwargs["prompt"],
            kwargs["negative_prompt"],
            kwargs["height"],
            kwargs["width"],
            kwargs["num_frames"],
            kwargs["num_inference_steps"],
            kwargs["guidance_scale"],
            kwargs["seed"],
            attention_backend=kwargs["attention_backend"],
            parallel=parallel,
            fully_eager=True,
        )
    if use_ce:
        assert ce_completed, f"Rank {rank} did not complete a Ulysses CE exchange"

    if rank == 0:
        assert generated_video is not None, (
            "Rank 0 produced no video — distributed Wan LPIPS decode ownership is broken."
        )
        _save_lpips_video_mp4(
            generated_video,
            kwargs["generated_path"],
            frame_rate=kwargs["frame_rate"],
        )

    if dist.is_initialized():
        dist.barrier()


def _run_wan22_t2v_lpips_case(
    tmp_path: Path,
    variant_name: str,
    parallel: dict[str, int | str],
    within_build_reference: Path | None = None,
    within_build_threshold: float | None = None,
    *,
    attention_backend: str = WAN22_MULTI_GPU_LPIPS_ATTENTION_BACKEND,
    golden_video: str = WAN22_MULTI_GPU_LPIPS_GOLDEN_VIDEO,
    golden_threshold: float = WAN_MULTI_GPU_GOLDEN_BACKSTOP_LPIPS_THRESHOLD,
) -> None:
    _skip_if_insufficient_gpus_for_parallel(parallel)
    parallel_cfg = _parallel_config(**parallel)
    generated_path = tmp_path / f"wan22_t2v_generated_{variant_name}.mp4"
    golden_path = _golden_media_path(
        tmp_path,
        golden_video,
        f"Wan 2.2 {attention_backend} fully-eager LPIPS golden video",
    )

    run_test_in_distributed(
        world_size=parallel_cfg.n_workers,
        test_fn=_wan22_lpips_distributed_worker,
        model_path=_lpips_model_path("Wan2.2-T2V-A14B-Diffusers"),
        generated_path=str(generated_path),
        prompt=WAN22_LPIPS_PROMPT,
        negative_prompt=WAN22_LPIPS_NEGATIVE_PROMPT,
        height=WAN22_LPIPS_HEIGHT,
        width=WAN22_LPIPS_WIDTH,
        num_frames=WAN22_LPIPS_NUM_FRAMES,
        num_inference_steps=WAN22_LPIPS_NUM_INFERENCE_STEPS,
        guidance_scale=WAN22_LPIPS_GUIDANCE_SCALE,
        seed=WAN22_LPIPS_SEED,
        frame_rate=WAN22_LPIPS_FRAME_RATE,
        parallel=parallel,
        attention_backend=attention_backend,
    )

    assert generated_path.is_file(), f"Distributed run did not produce {generated_path}"
    golden_score = _run_lpips_eval(
        tmp_path,
        f"wan22_t2v_{variant_name}",
        "video",
        WAN22_LPIPS_PROMPT,
        golden_path,
        generated_path,
    )
    if within_build_reference is not None:
        assert within_build_threshold is not None
        # Compute both scores before asserting so a failure shows both gates.
        within_build_score = _run_lpips_eval(
            tmp_path,
            f"wan22_t2v_{variant_name}_within_build",
            "video",
            WAN22_LPIPS_PROMPT,
            within_build_reference,
            generated_path,
        )
        _assert_lpips_below_threshold(
            within_build_score,
            within_build_threshold,
            label=f"{variant_name} vs within-build single-GPU reference (parallelism gate)",
        )
    _assert_lpips_below_threshold(
        golden_score,
        golden_threshold,
        label=f"{variant_name} vs frozen golden",
    )


@pytest.mark.parametrize(
    "variant_name,parallel,within_build_threshold",
    WAN22_LPIPS_MULTI_GPU_VARIANTS,
    ids=[variant[0] for variant in WAN22_LPIPS_MULTI_GPU_VARIANTS],
)
def test_wan22_t2v_lpips_against_golden_multi_gpu(
    _visual_gen_deps,
    tmp_path,
    variant_name,
    parallel,
    within_build_threshold,
    wan22_within_build_reference,
):
    # Test name kept (test-db lists and waives.txt reference it); the primary
    # gate is now the within-build parallelism check, with the frozen golden
    # retained as a loose catastrophic backstop.
    _run_wan22_t2v_lpips_case(
        tmp_path,
        variant_name,
        parallel,
        wan22_within_build_reference,
        within_build_threshold,
    )


@pytest.mark.parametrize(
    "variant_name,parallel,within_build_threshold",
    WAN22_LPIPS_TP_VARIANTS,
    ids=[variant[0] for variant in WAN22_LPIPS_TP_VARIANTS],
)
def test_wan22_t2v_lpips_against_golden_tp(
    _visual_gen_deps,
    tmp_path,
    variant_name,
    parallel,
    within_build_threshold,
    wan22_within_build_reference,
):
    _run_wan22_t2v_lpips_case(
        tmp_path,
        variant_name,
        parallel,
        wan22_within_build_reference,
        within_build_threshold,
    )


@pytest.mark.skip_less_device(4)
@pytest.mark.skipif(
    torch.cuda.device_count() >= 4
    and any(torch.cuda.get_device_capability(rank) not in ((10, 0), (10, 3)) for rank in range(4)),
    reason="Head-group CE quality comparison requires four SM100 or SM103 GPUs",
)
def test_wan22_t2v_ce_lpips_against_golden(
    _visual_gen_deps: object,
    tmp_path: Path,
    wan22_vanilla_within_build_reference: Path,
) -> None:
    _run_wan22_t2v_lpips_case(
        tmp_path,
        "ulysses4_ce_5_5",
        {"ulysses_size": 4, "ulysses_head_plan": "5,5"},
        wan22_vanilla_within_build_reference,
        WAN_MULTI_GPU_EXACT_WITHIN_BUILD_LPIPS_THRESHOLD,
        attention_backend="VANILLA",
        golden_video="wan22_t2v_lpips_golden_video.mp4",
        # Match the existing single-GPU Wan2.2 check against this frozen golden.
        golden_threshold=0.25,
    )


def _wan22_fp8_ce_quality_worker(
    rank: int, world_size: int, model_path: str, output_dir: str
) -> None:
    """Compare eager and captured CE requests on one warmed FP8 model."""
    import json
    import queue

    from defs.examples.visual_gen.visual_gen_test_utils import _lpips_deterministic_algorithms

    from tensorrt_llm._torch.visual_gen.executor import DiffusionExecutor, DiffusionRequest
    from tensorrt_llm._torch.visual_gen.memory_monitor import WorkerMemoryMonitor
    from tensorrt_llm._torch.visual_gen.pipeline import token_sharded_ce_workspaces
    from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
    from tensorrt_llm.visual_gen.args import VisualGenArgs
    from tensorrt_llm.visual_gen.params import VisualGenParams

    args = VisualGenArgs(
        model=model_path,
        quant_config={"quant_algo": "FP8_BLOCK_SCALES", "dynamic": True},
        parallel_config={
            "tp_size": world_size,
            "tp_layout": "token_sharded",
            "tp_gather_mode": "copy_engine",
            "tp_reduce_scatter_mode": "copy_engine",
        },
        attention_config={"backend": "VANILLA"},
        torch_compile_config={"enable": False, "enable_autotune": False},
        cuda_graph_config={"enable": True},
        compilation_config={
            "resolutions": [(WAN22_LPIPS_HEIGHT, WAN22_LPIPS_WIDTH)],
            "num_frames": [WAN22_LPIPS_NUM_FRAMES],
        },
    )
    with _lpips_deterministic_algorithms(fully_eager=True), torch.no_grad():
        torch.cuda.reset_peak_memory_stats(rank)
        pipeline = PipelineLoader(args, device=f"cuda:{rank}").load()
        metrics = {
            "rank": rank,
            "startup_peak_allocated_bytes": torch.cuda.max_memory_allocated(rank),
            "startup_peak_reserved_bytes": torch.cuda.max_memory_reserved(rank),
            "arms": {},
        }
        try:
            helpers = [model.sharder._tp for _, model in pipeline.transformer_quant_models()]
            assert helpers
            assert all(h.gather_mode == h.reduce_scatter_mode == "copy_engine" for h in helpers)
            assert pipeline.warmup_cache_key(512, 512, num_frames=61) in pipeline._warmed_up_shapes
            runners = pipeline._cuda_graph_runners
            assert runners and all(runner.graphs for runner in runners.values())
            graph_counts = {name: len(runner.graphs) for name, runner in runners.items()}
            workspaces = token_sharded_ce_workspaces(pipeline)
            assert {type(w).__name__ for w in workspaces} == {"CeAllGather", "CeReduceScatter"}
            assert all(w._captured for w in workspaces)

            # Exercise real executor requests without starting IPC sender threads.
            executor = DiffusionExecutor.__new__(DiffusionExecutor)
            executor.pipeline = pipeline
            executor.visual_gen_args = args
            executor.rank, executor.world_size, executor.device_id = rank, world_size, rank
            executor.in_client_process = True
            executor._request_status_group = None
            executor.response_queue = queue.Queue()
            executor.memory_monitor = WorkerMemoryMonitor(rank, rank, world_size)
            drains = dict.fromkeys(workspaces, 0)
            with ExitStack() as instrumentation:
                for workspace in workspaces:
                    original = workspace.drain

                    def drain(_workspace=workspace, _original=original) -> None:
                        drains[_workspace] += 1
                        _original()

                    instrumentation.enter_context(patch.object(workspace, "drain", drain))
                for request_id, (label, mode, graphs) in enumerate(
                    (
                        ("nccl", "nccl", False),
                        ("copy_engine", "copy_engine", False),
                        ("copy_engine_cuda_graph", "copy_engine", True),
                    )
                ):
                    for helper in helpers:
                        helper.reduce_scatter_mode = mode
                    before = {w: (w.ce_use_count, w._replays, drains[w]) for w in workspaces}
                    request = DiffusionRequest(
                        request_id=request_id,
                        prompt=[WAN22_LPIPS_PROMPT],
                        params=VisualGenParams(
                            negative_prompt=WAN22_LPIPS_NEGATIVE_PROMPT,
                            height=WAN22_LPIPS_HEIGHT,
                            width=WAN22_LPIPS_WIDTH,
                            num_frames=WAN22_LPIPS_NUM_FRAMES,
                            num_inference_steps=WAN22_LPIPS_NUM_INFERENCE_STEPS,
                            guidance_scale=WAN22_LPIPS_GUIDANCE_SCALE,
                            seed=WAN22_LPIPS_SEED,
                        ),
                    )
                    torch.cuda.synchronize(rank)
                    torch.cuda.reset_peak_memory_stats(rank)
                    with ExitStack() as execution:
                        if not graphs:
                            for runner in runners.values():
                                execution.enter_context(patch.object(runner, "enabled", False))
                        executor.process_request(request)
                    torch.cuda.synchronize(rank)
                    arm = {
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(rank),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(rank),
                        "workspaces": {},
                    }
                    for workspace in workspaces:
                        used, replays, drained = before[workspace]
                        name = type(workspace).__name__
                        expected_ce = name == "CeAllGather" or mode == "copy_engine"
                        assert (workspace.ce_use_count > used) == expected_ce, (label, name)
                        assert (workspace._replays > replays) == graphs, (label, name)
                        assert drains[workspace] > drained, (label, name)
                        assert not any(workspace._in_flight) and not workspace._needs_recovery
                        arm["workspaces"][name] = {
                            "ce_uses": workspace.ce_use_count - used,
                            "replays": workspace._replays - replays,
                            "drains": drains[workspace] - drained,
                        }
                    assert graph_counts == {name: len(r.graphs) for name, r in runners.items()}
                    assert all(h.plan.is_padded for h in helpers)
                    assert all(h.effective_gather_mode == "copy_engine" for h in helpers)
                    assert all(h.effective_reduce_scatter_mode == mode for h in helpers)
                    metrics["arms"][label] = arm
                    if rank == 0:
                        response = executor.response_queue.get_nowait()
                        assert response.error_msg is None, response.error_msg
                        assert response.output is not None
                        result = response.output
                        try:
                            result.to_tensor()
                            assert (
                                result.video is not None and result.video.float().std().item() > 0
                            )
                            _save_lpips_video_mp4(
                                result.video.detach().cpu(),
                                Path(output_dir) / f"wan22_fp8_{label}.mp4",
                                WAN22_LPIPS_FRAME_RATE,
                            )
                        finally:
                            result.release_handles()
                        del response, result
            per_rank = [None] * world_size
            dist.all_gather_object(per_rank, metrics, group=executor._request_status_group)
            if rank == 0:
                report = json.dumps(per_rank, indent=2) + "\n"
                (Path(output_dir) / "ce_quality_metrics.json").write_text(report)
                print("CE_QUALITY_METRICS " + report, flush=True)
        finally:
            pipeline.cleanup()


@pytest.mark.skip_less_device(4)
def test_wan22_fp8_ce_reduce_scatter_quality(_visual_gen_deps, tmp_path):
    """A full-model reorder-quality gate that verifies production CE dispatch actually ran."""
    from tensorrt_llm._utils import is_sm_100f

    if not is_sm_100f():
        pytest.skip("Copy-engine block-scale FP8 requires an SM100-family GPU")
    run_test_in_distributed(
        world_size=4,
        test_fn=_wan22_fp8_ce_quality_worker,
        model_path=get_checkpoint("Wan2.2-T2V-A14B-Diffusers"),
        output_dir=str(tmp_path),
    )
    score = _run_lpips_eval(
        tmp_path,
        "wan22_fp8_ce_reduce_scatter",
        "video",
        WAN22_LPIPS_PROMPT,
        tmp_path / "wan22_fp8_nccl.mp4",
        tmp_path / "wan22_fp8_copy_engine.mp4",
    )
    _assert_lpips_below_threshold(
        score,
        WAN_MULTI_GPU_REORDERED_WITHIN_BUILD_LPIPS_THRESHOLD,
        label="FP8 copy-engine reduce-scatter vs same-build NCCL",
    )

    graph_score = _run_lpips_eval(
        tmp_path,
        "wan22_fp8_ce_cuda_graph",
        "video",
        WAN22_LPIPS_PROMPT,
        tmp_path / "wan22_fp8_copy_engine.mp4",
        tmp_path / "wan22_fp8_copy_engine_cuda_graph.mp4",
    )
    _assert_lpips_below_threshold(
        graph_score,
        WAN_MULTI_GPU_EXACT_WITHIN_BUILD_LPIPS_THRESHOLD,
        label="FP8 CUDA-graph CE vs same-build eager CE",
    )
