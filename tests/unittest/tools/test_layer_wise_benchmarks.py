# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from subprocess import check_call

import pytest
import torch
import yaml
from utils.llm_data import llm_models_root
from utils.util import skip_pre_blackwell


@pytest.fixture(scope="module", autouse=True)
def require_nsys_cuda_tracing():
    """Skip all tests in this module when nsys cannot record CUDA kernel activity.

    Every test here captures an nsys trace and feeds it to parse.py or
    parse_e2e.py, which require CUDA kernel events. On nodes where the host
    driver cannot natively serve the container's CUDA stack (CUDA forward
    compatibility mode), the workload runs normally but nsys silently records
    no CUDA activity: whole-process traces contain NVTX ranges only, and with
    `-c cudaProfilerApi` no report is produced at all because the profiler
    start callback is never delivered (https://nvbugs/6162541). Detect this
    once with a small canary run and skip with a clear reason instead of
    failing inside the parsers.
    """
    if torch.cuda.device_count() < 1:
        # No GPU visible: let the per-test GPU-count checks report their own
        # skip reason.
        return

    def environment_summary(profile_stdout: str) -> str:
        # Enough context to act on the skip from the CI log alone: which
        # libcuda the canary actually loaded (host driver vs. the container's
        # forward-compat one), the host driver version, and the nsys version.
        parts = []
        if m := re.search(r"LIBCUDA: (\S+)", profile_stdout):
            parts.append(f"canary loaded {m.group(1)}")
        for cmd, label in (
            (["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], "host driver"),
            (["nsys", "--version"], "nsys"),
        ):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if lines := out.stdout.strip().splitlines():
                    parts.append(f"{label} {lines[-1]}")
            except (OSError, subprocess.SubprocessError):
                pass
        return "; ".join(parts)

    canary_code = (
        "import torch\n"
        "a = torch.ones(1024, device='cuda')\n"
        "torch.cuda.synchronize()\n"
        "print((a + a).sum().item())\n"
        "for line in open('/proc/self/maps'):\n"
        "    if 'libcuda.so' in line:\n"
        "        print('LIBCUDA:', line.split()[-1])\n"
        "        break\n"
    )
    profile_stdout = ""
    with tempfile.TemporaryDirectory() as tmpdir:
        report_path = Path(tmpdir) / "canary.nsys-rep"
        sqlite_path = Path(tmpdir) / "canary.sqlite"
        try:
            profile_result = subprocess.run(
                [
                    "nsys",
                    "profile",
                    "-t",
                    os.environ.get("NSYS_CUDA_TRACE_MODE") or "cuda-sw",
                    "-s",
                    "none",
                    "--cpuctxsw",
                    "none",
                    "-o",
                    str(report_path),
                    "--force-overwrite",
                    "true",
                    sys.executable,
                    "-c",
                    canary_code,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=600,
            )
            profile_stdout = profile_result.stdout
            subprocess.run(
                [
                    "nsys",
                    "export",
                    "--type",
                    "sqlite",
                    "-o",
                    str(sqlite_path),
                    "--force-overwrite=true",
                    str(report_path),
                ],
                check=True,
                capture_output=True,
                timeout=600,
            )
        except (OSError, subprocess.SubprocessError) as e:
            pytest.skip(
                f"nsys cannot profile CUDA on this node: {e}"
                f" ({environment_summary(profile_stdout)})"
            )
        conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        try:
            num_kernel_tables = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'"
                " AND name = 'CUPTI_ACTIVITY_KIND_KERNEL'"
            ).fetchone()[0]
        finally:
            conn.close()
    if num_kernel_tables == 0:
        pytest.skip(
            "nsys records no CUDA kernel activity on this node, e.g. because"
            " the host driver cannot natively serve the container's CUDA stack"
            " (CUDA forward compatibility mode); the layer-wise benchmark"
            " parsers require CUDA kernel events (https://nvbugs/6162541)"
            f" ({environment_summary(profile_stdout)})"
        )


def _assert_logged_nvmmh_config(llm_root: Path, profile_dir: str, world_size: int, expected: str):
    log_path = (
        llm_root
        / "examples"
        / "layer_wise_benchmarks"
        / profile_dir
        / f"report_np{world_size}_rank0.log"
    )
    marker = f"Layer-wise benchmarks: Autotuner nvmmh_config={expected}"
    assert marker in log_path.read_text(), f"Missing {marker!r} in {log_path}"


# The pinned DeepSeek FP4 checkpoint requires SM100+, so this is guarded with
# skip_pre_blackwell like its siblings below. https://nvbugs/6337228 was exactly
# this test aborting (rc 134/1) on the A10 pre-merge stage.
@skip_pre_blackwell
@pytest.mark.parametrize("world_size", [1, 4])
def test_deepseek_r1_ctx_dep(llm_root, world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size:d} GPUs to run this test")
    model_root = llm_models_root(check=True)
    profile_dir = f"profiles/test_deepseek_r1_ctx_dep_{world_size}"
    check_call(
        [
            "./mpi_launch.sh",
            "./run.sh",
            "config_ctx.yaml",
            "--model",
            model_root / "DeepSeek-R1" / "DeepSeek-R1-0528-FP4-v2",
            "--enable-autotuner-nvmmh",
        ],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
        env={
            **os.environ,
            "NP": f"{world_size:d}",
            "PROFILE_DIR": profile_dir,
        },
    )
    _assert_logged_nvmmh_config(llm_root, profile_dir, world_size, "NvMMHConfig(max_tactics=5)")
    check_call(
        ["python3", "parse.py", "--profile-dir", profile_dir, f"--world-size={world_size}"],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
    )


# The pinned DeepSeek FP4 checkpoint requires SM100+.
@skip_pre_blackwell
@pytest.mark.parametrize("world_size", [1, 4])
def test_deepseek_r1_ctx_tep(llm_root, world_size, tmp_path):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size:d} GPUs to run this test")
    model_root = llm_models_root(check=True)
    bench_dir = llm_root / "examples" / "layer_wise_benchmarks"
    config_data = yaml.safe_load((bench_dir / "config_ctx.yaml").read_text())
    config_data["enable_autotuner_nvmmh"] = True
    config_path = tmp_path / "config_ctx_nvmmh.yaml"
    config_path.write_text(yaml.safe_dump(config_data))
    profile_dir = f"profiles/test_deepseek_r1_ctx_tep_{world_size}"
    check_call(
        [
            "./mpi_launch.sh",
            "./run.sh",
            str(config_path),
            "--model",
            model_root / "DeepSeek-R1" / "DeepSeek-R1-0528-FP4-v2",
            "--no-enable-attention-dp",
            "--moe-backend=TRTLLM",
        ],
        cwd=bench_dir,
        env={
            **os.environ,
            "NP": f"{world_size:d}",
            "PROFILE_DIR": profile_dir,
        },
    )
    _assert_logged_nvmmh_config(llm_root, profile_dir, world_size, "NvMMHConfig(max_tactics=5)")
    check_call(
        ["python3", "parse.py", "--profile-dir", profile_dir, f"--world-size={world_size}"],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
    )


# The pinned config (DeepSeek-V3.2 with the DEEPGEMM MoE backend) targets SM100+.
@skip_pre_blackwell
@pytest.mark.parametrize("world_size", [1, 4])
def test_deepseek_v32_ctx_dep(llm_root, world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size:d} GPUs to run this test")
    model_root = llm_models_root(check=True)
    profile_dir = f"profiles/test_deepseek_v32_ctx_dep_{world_size}"
    check_call(
        [
            "./mpi_launch.sh",
            "./run.sh",
            "config_ctx.yaml",
            "--model",
            model_root / "DeepSeek-V3.2-Exp-hf",
            "--tokens-per-block=64",
            "--moe-backend=DEEPGEMM",
        ],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
        env={
            **os.environ,
            "NP": f"{world_size:d}",
            "PROFILE_DIR": profile_dir,
        },
    )
    check_call(
        ["python3", "parse.py", "--profile-dir", profile_dir, f"--world-size={world_size}"],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
    )


# The pinned DeepSeek FP4 checkpoint requires SM100+.
@pytest.mark.skip(
    reason="--scaled-from makes the CTX prefill pack come out all-NaN, independently of "
    "the MoE backend: on 4x B200 every combination of gen backend (CUTEDSL, CUTLASS) and "
    "prefill backend (CUTLASS, DEEPGEMM) fails the NaN check, while the same command "
    "without --scaled-from passes. Re-enable once weak scaling yields finite activations."
)
@skip_pre_blackwell
@pytest.mark.parametrize("world_size", [4])
def test_deepseek_r1_gen_scaled_from_16_dep(llm_root, world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size:d} GPUs to run this test")
    model_root = llm_models_root(check=True)
    profile_dir = f"profiles/test_deepseek_r1_gen_scaled_from_16_dep_{world_size}"
    check_call(
        [
            "./mpi_launch.sh",
            "./run.sh",
            "config_gen.yaml",
            "--model",
            model_root / "DeepSeek-R1" / "DeepSeek-R1-0528-FP4-v2",
            "--layer-indices=5,6",
            "--scaled-from=16",
            "--moe-backend=CUTEDSL",
        ],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
        env={
            **os.environ,
            "NP": f"{world_size:d}",
            "PROFILE_DIR": profile_dir,
        },
    )
    check_call(
        ["python3", "parse.py", "--profile-dir", profile_dir, f"--world-size={world_size}"],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
    )


@pytest.mark.parametrize("world_size", [1, 4])
def test_nemotron_gen_dep(llm_root, world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size:d} GPUs to run this test")
    model_root = llm_models_root(check=True)
    profile_dir = f"profiles/test_nemotron_gen_dep_{world_size}"
    check_call(
        [
            "./mpi_launch.sh",
            "./run.sh",
            "config_gen.yaml",
            "--model",
            model_root / "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
            "--layer-indices=4,5,6",
            "--mamba-ssm-cache-dtype=float16",
            "--use-kv-cache-manager-v2",
        ],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
        env={
            **os.environ,
            "NP": f"{world_size:d}",
            "PROFILE_DIR": profile_dir,
        },
    )
    _assert_logged_nvmmh_config(llm_root, profile_dir, world_size, "None")
    check_call(
        ["python3", "parse.py", "--profile-dir", profile_dir, f"--world-size={world_size}"],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
    )


@pytest.mark.parametrize("world_size", [1, 4])
def test_qwen3_next_gen_tep(llm_root, world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size:d} GPUs to run this test")
    model_root = llm_models_root(check=True)
    profile_dir = f"profiles/test_qwen3_next_gen_tep_{world_size}"
    check_call(
        [
            "./mpi_launch.sh",
            # The TRTLLM MoE routes inside its kernel without attention DP, so the
            # default --balance-method needs the top-k computed outside it.
            "-x",
            "TLLM_TRTLLMGEN_FORCE_SEPARATED_ROUTING=1",
            "./run.sh",
            "config_gen.yaml",
            "--model",
            model_root / "Qwen3" / "Qwen3-Next-80B-A3B-Instruct",
            "--layer-indices=6,7",
            "--no-enable-attention-dp",
            "--mamba-ssm-cache-dtype=float16",
            "--moe-backend=TRTLLM",
            "--use-kv-cache-manager-v2",
        ],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
        env={
            **os.environ,
            "NP": f"{world_size:d}",
            "PROFILE_DIR": profile_dir,
        },
    )
    check_call(
        ["python3", "parse.py", "--profile-dir", profile_dir, f"--world-size={world_size}"],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
    )


# Kimi K3's MXFP4 routed experts and KDA kernels require SM100+.
@skip_pre_blackwell
@pytest.mark.parametrize("world_size", [1, 4])
def test_kimi_k3_gen_dep(llm_root, world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size:d} GPUs to run this test")
    model_root = llm_models_root(check=True)
    profile_dir = f"profiles/test_kimi_k3_gen_dep_{world_size}"
    if world_size == 1:
        # EP1 puts all 896 experts on one GPU, and GEN builds a second (prefill)
        # model, so halve the slice: layer 6 is KDA and 7 is MLA, still covering
        # both attention paths. Balanced routing needs the top-k computed outside
        # the MoE kernel, which only happens once there is expert parallelism.
        layer_args = ["--layer-indices=6,7", "--balance-method=NotModified"]
    else:
        # 0-based: three KDA layers then one full-attention (MLA) layer.
        layer_args = ["--layer-indices=4,5,6,7"]
    check_call(
        [
            "./mpi_launch.sh",
            "./run.sh",
            "config_gen.yaml",
            "--model",
            model_root / "Kimi-K3",
            *layer_args,
            "--tokens-per-block=64",
            # SiTU routed experts support no other backend. The prefill runner
            # that GEN builds stays on its AUTO default, which resolves to TRTLLM.
            "--moe-backend=TRTLLM",
            # 1 golden + 3 draft tokens per generation step.
            "--batch-size=32",
            "--seq-len-q=4",
            "--spec-max-draft-len=3",
        ],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
        env={
            **os.environ,
            "NP": f"{world_size:d}",
            "PROFILE_DIR": profile_dir,
        },
    )
    check_call(
        ["python3", "parse.py", "--profile-dir", profile_dir, f"--world-size={world_size}"],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
    )


@skip_pre_blackwell
@pytest.mark.parametrize("world_size", [1])
def test_gpt_oss_gen_engine(llm_root, world_size, tmp_path):
    """The engine backend (a modeling_v2 target, first 4 of 36 layers) end to end.

    Pins the decoder-runner internals the engine path builds its batch with, the loader hooks
    that truncate the checkpoint, and the route retry: the gpt-oss route pins 36 layers.
    """
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size:d} GPUs to run this test")
    model_root = llm_models_root(check=True)
    config = tmp_path / "config_gen_engine.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "layer_indices": [0, 1, 2, 3],
                "run_type": "GEN",
                "backend": "engine",
                "use_cuda_graph": True,
                "batch_size": [1, 8],
                "seq_len_q": 1,
                "seq_len_kv_cache": 1024,
                "llm_args": {
                    "modeling_v2": "require",
                    "kv_cache_config": {"free_gpu_memory_fraction": 0.5},
                },
            }
        )
    )
    result = subprocess.run(
        [
            "./mpi_launch.sh",
            "./run.sh",
            str(config),
            "--model",
            model_root / "gpt_oss/gpt-oss-120b",
        ],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
        env={**os.environ, "NP": f"{world_size:d}", "PROFILE": "0"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=1800,
    )
    print(result.stdout)
    assert result.returncode == 0
    # A model built whole would also run: check that 4 of the 36 layers were built.
    assert "Layer-wise benchmarks: cut to 4 layers: num_hidden_layers" in result.stdout
    assert re.search(r"hid [1-9]\d* checkpoint tensors of layers 4\.\.35", result.stdout)
    assert "the route refused the 4-layer config" in result.stdout


# The pinned DeepSeek-V3-Lite NVFP4 checkpoint requires SM100+; on older
# architectures the benchmark crashes the test process (seen on A10, where
# this module runs as part of the unittest/tools directory).
@skip_pre_blackwell
@pytest.mark.parametrize("world_size", [1, 4])
def test_performance_alignment(llm_root, world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size:d} GPUs to run this test")
    model_root = llm_models_root(check=True)
    profile_dir = f"profiles/test_performance_alignment_{world_size}"
    check_call(
        [
            "./sample_performance_alignment.sh",
        ],
        cwd=llm_root / "examples" / "layer_wise_benchmarks",
        env={
            **os.environ,
            "MODEL": model_root / "DeepSeek-V3-Lite" / "nvfp4_moe_only",
            "NP": f"{world_size:d}",
            "PROFILE_DIR": profile_dir,
        },
    )
