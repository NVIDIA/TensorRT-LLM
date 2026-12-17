# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Share Python imports across small, serial VisualGen entries on one B200 shard.

Keep a separate pytest session for each test-list entry. Combining command lines
would apply the last -k or -m expression to every file. Separate sessions also
preserve module teardown, rank-pool shutdown and each entry's JUnit report.
"""

import gc
import json
import os
import re
import shlex
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

_ROOT = "unittest/_torch/visual_gen/"
# Never promote a new file into a shared interpreter implicitly.
_SMALL = {
    "quant_ops",
    "wan_dup_up3d",
    "attention_qkv_share",
    "qwen_image_registry",
    "qwen_image_layered_registry",
    "cosmos3_step_precision_component",
    "cosmos3_action",
    "cosmos3_distilled",
    "offloading",
    "warmup",
}
_ATTENTION = {
    "prims_dense_attention",
    "flash_attention_4",
    "flashinfer_prefill",
    "deco_attention",
    "cute_fmha",
    "cudnn_sdpa",
    "prims_routed_attention",
    "block_sparse_attention",
    "trtllm_context_attention",
    "sol_attention",
    "sol_predictor",
}
_DISTRIBUTED = {
    2: (
        {
            "parallel_vae",
            "parallel_conv",
            "parallel_attention",
            "ltx2_parallel_vae",
            "parallel_group_norm",
        },
        {"block_causal_attention_ulysses", "ulysses_sage_attention"},
        {"wan_token_sharded_tp", "wan_tp"},
    ),
    4: (
        {"visual_gen_mapping", "ulysses_attention"},
        {"wan_token_sharded_tp", "token_sharded_tp_collectives"},
    ),
    8: ({"token_sharded_tp_collectives", "wan_token_sharded_tp", "visual_gen_mapping"},),
}

# Populated only for later items in the same pytest session. Consume once so a
# retry always runs the failed entry again.
RESULT = pytest.StashKey[tuple[str, int]]()


def _group(case: str, gpus: int) -> set[str] | None:
    args = shlex.split(case)
    if not args or not args[0].startswith(_ROOT):
        return None
    path = args[0][len(_ROOT) :]
    directory, _, filename = path.rpartition("/")
    if not (filename.startswith("test_") and filename.endswith(".py")):
        return None
    name = filename[5:-3]
    if gpus == 1 and len(args) == 1:
        if not directory and name in _SMALL:
            return _SMALL
        if directory == "modeling_v2/catalog/attention" and name in _ATTENTION:
            return _ATTENTION
    if len(args) == 1 or (len(args) == 3 and args[1] in ("-k", "-m")):
        for group in _DISTRIBUTED.get(gpus, ()):
            if directory == "multi_gpu" and name in group:
                return group
    return None


def peers(
    request: pytest.FixtureRequest, case: str, stage: str | None, workers: Callable[[str], int]
) -> list[tuple[pytest.Item, str]]:
    """Only look ahead in the final, CBTS-filtered shard, never the raw list."""
    if not case.startswith(_ROOT) or not stage or hasattr(request.config, "workerinput"):
        return []
    # A coverage collector attributes the entire child process to one outer ID.
    if os.environ.get("CBTS_COVERAGE_CONFIG") or os.environ.get("LLM_TEST_PARALLEL_OVERRIDE"):
        return []
    match = re.fullmatch(r"DGX_B200(?:-([248])_GPUs)?-PyTorch-\d+", stage)
    if not match:
        return []
    gpus = int(match[1] or 1)
    group = _group(case, gpus)
    if group is None:
        return []
    items = request.session.items
    result = []
    seen = set()
    for item in items[items.index(request.node) :]:
        if not isinstance(item, pytest.Function) or item.originalname != "test_unittests_v2":
            continue
        other = item.callspec.params["case"]
        if not other.startswith(_ROOT) or _group(other, gpus) is not group:
            continue
        # Different filters of a single module may rely on a fresh import.
        path = other.split()[0]
        if path in seen:
            continue
        if (
            RESULT in item.stash
            or workers(other) != 1
            or any(
                item.get_closest_marker(name)
                for name in ("skip", "skipif", "xfail", "timeout", "isolation")
            )
        ):
            if item is request.node:
                return []
            continue
        seen.add(path)
        result.append((item, other))
        if len(result) == 4:
            break
    return result[1:]


def run(
    peers: list[tuple[pytest.Item, str]],
    command: list[str],
    case: str,
    report_id: str,
    output_xml: str,
    filename: Callable[[str], str],
    arguments: Callable[[str], list[str]],
    run_command: Callable[[list[str]], int],
) -> int:
    """Leave the original outer items, report IDs, failure and skip handling intact."""
    jobs = [(case, report_id, output_xml, arguments(case))]
    for _, other in peers:
        path = Path(output_xml).with_name(f"results-sub-unittests-{filename(other)}.xml")
        path.unlink(missing_ok=True)
        jobs.append((other, str(uuid.uuid4()), str(path), arguments(other)))
    status = Path(output_xml).with_suffix(".batch.json")
    status.unlink(missing_ok=True)
    code = run_command(["-m", __name__, str(status), json.dumps(jobs), *command[2:]])
    codes = json.loads(status.read_text()) if status.is_file() else []
    status.unlink(missing_ok=True)
    if code:
        # An OOM or timeout can exit the process before pytest returns. Charge
        # the interruption to the active entry, keeping earlier reports valid.
        if len(codes) == len(jobs):
            codes[-1] = code
        else:
            codes.append(code)
    if not codes:
        return int(pytest.ExitCode.INTERNAL_ERROR)
    for (item, _), job, exit_code in zip(peers, jobs[1:], codes[1:]):
        item.stash[RESULT] = (job[1], exit_code)
    return codes[0]


def _main(status: str, jobs: list[tuple[str, str, str, list[str]]], options: list[str]) -> None:
    codes = []
    for case, report_id, xml, args in jobs:
        print(f"Running {case}", flush=True)
        env = {"TRTLLM_UNITTEST_ENTRY": case, "TRTLLM_UNITTEST_REPORT_ID": report_id}
        argv = [*options, *args, "-p", "no:xdist", f"--periodic-junit-xmlpath={xml}"]
        # Imports can change the MPI environment and pytest can change sys.path.
        with (
            patch.dict(os.environ, env),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(sys, "argv", ["pytest", *argv]),
        ):
            code = pytest.main(argv)
        codes.append(int(code))
        if not code and not Path(xml).is_file():
            codes[-1] = int(pytest.ExitCode.INTERNAL_ERROR)
        progress = Path(status).with_suffix(".tmp")
        progress.write_text(json.dumps(codes))
        progress.replace(status)
        # Stop on the first failure. Unattempted entries run normally in fresh processes.
        if codes[-1] or len(codes) == len(jobs):
            break
        gc.collect()
        if "torch" in sys.modules:
            import torch

            if torch.distributed.is_initialized():
                break
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                # Small helpers can retain seed tensors. Leave a fresh process
                # to the next entry if more than 1 MiB of live tensors remains.
                if torch.cuda.memory_allocated() > 1024**2:
                    break


if __name__ == "__main__":
    _main(sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:])
