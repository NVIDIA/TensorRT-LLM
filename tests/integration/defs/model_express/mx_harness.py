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
"""Shared pytest-side helpers for the ModelExpress donor/receiver qualification harness.

The harness runs three roles of `mx_e2e_worker.py` on disjoint GPU sets: an HF
baseline, a live MX donor that publishes its weights, and an MX receiver that
starts from a metadata-only snapshot and can only succeed through a real P2P
transfer. A cross-node row runs the donor on another node, through the
`mx_peer_agent.py` of that node (see `RemoteWorker`). Test modules keep their
case tables and orchestration; everything
reusable lives here so that additional qualification tests (for example the
post-merge accuracy canaries) share one definition of snapshots, worker
launching, transfer evidence, and weight-manifest comparison.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn
from urllib.parse import urlparse

import pytest
import torch
from packaging.version import InvalidVersion, Version

from defs.model_express.mx_evidence import (
    DONOR_PROCESS_FAILURE_MARKERS,
    DONOR_PROCESS_FAILURE_OVERLAP,
    check_receiver_log,
    rdma_transfers_by_rank,
)
from defs.model_express.mx_peer_agent import TERMINATE_GRACE_S, write_atomic
from defs.trt_test_alternative import cleanup_process_tree, popen
from tensorrt_llm._torch.weight_sharing import (
    WEIGHT_MANIFEST_FILE_PATTERN,
    ArtifactIdentity,
    WeightManifest,
    WeightManifestDiff,
    compare_weight_manifests,
    load_weight_manifest,
)

WORKER_PATH = Path(__file__).with_name("mx_e2e_worker.py")
WEIGHT_SUFFIXES = frozenset({".bin", ".ckpt", ".gguf", ".pt", ".pth", ".safetensors"})
SAFETENSORS_INDEX = "model.safetensors.index.json"
# The decoder-layer number in a checkpoint tensor name such as `model.layers.3.mlp.gate.weight`.
_DECODER_LAYER_PATTERN = re.compile(r"^model\.layers\.(\d+)\.")
# A numbered layer of any stack, such as a vision encoder's `vision_tower.encoder.layers.20.`.
_ANY_LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.\d+\.")
MINIMUM_MODELEXPRESS_VERSION = Version("0.5.1")
_MODELEXPRESS_VERSION_PREFIX = "MODELEXPRESS_VERSION="
MX_PREFLIGHT_SCRIPT = """
import importlib.metadata as metadata
import importlib.util


def module_exists(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


assert module_exists("modelexpress.engines.trtllm"), "no TRT-LLM adapter is available"
from modelexpress.nixl_transfer import is_nixl_available

assert is_nixl_available(), "NIXL is unavailable"
print(f"MODELEXPRESS_VERSION={metadata.version('modelexpress')}")
"""

ROLES = ("baseline", "donor", "receiver")
# Exit status `mx_e2e_worker.py` uses when a receiver's own transfer
# self-check fails before any accuracy evaluation runs. The worker defines the
# same constant; `test_mx_accuracy_cases_have_references` pins the two together.
SELF_CHECK_FAILED_EXIT_CODE = 3
MX_ROLES = ("donor", "receiver")
# NIXL binds `MX_METADATA_PORT + device_id` in every rank. On one node, the
# donor and the receiver share one network namespace, so each side gets its own
# range.
DEFAULT_MX_METADATA_PORT = 5555
# The behavioral probe: every role must generate at least this many prompts and
# exactly this many greedy tokens per prompt (see `mx_e2e_worker.py`).
MIN_PROBE_PROMPTS = 8
MIN_PROBE_NEW_TOKENS = 32
# Transfer-tier manifests are compared on parameters only: the receiver's
# `cache_derived_state()` runs after the P2P boundary, so derived buffers are
# not part of the transferred contract there. Buffers are enforced at the
# final tier. Flip to `("param", "buffer")` once real runs show buffers are
# also byte-identical at the boundary.
TRANSFER_TIER_KINDS = ("param",)
FINAL_TIER_PAIRS = (("baseline", "donor"), ("baseline", "receiver"), ("donor", "receiver"))
# Behavioral probes a row can request from `mx_e2e_worker.py`. The image probe
# asks fixed questions about these images under
# `<models root>/multimodals/test_data`.
PROBES = ("text", "image")
IMAGE_PROBE_FILES = ("seashore.png", "inpaint.png")

ManifestKey = tuple[str, str, int]


@dataclass(frozen=True, kw_only=True)
class MxE2ECase:
    """One real-model qualification row for the shared MX harness.

    `final_manifest_exempt_patterns` lists `fnmatch` patterns of tensor names
    whose final-tier digest may legitimately differ between roles (never a
    numeric tolerance, never at the transfer tier). Every pattern needs a code
    comment explaining why; the current rows use none.

    `probe` selects the worker's behavioral probe: `text` sends token-ID
    prompts, and `image` sends image prompts so that vision-language rows also
    exercise the vision encoder on every role.

    `moe_ep_size` selects the MoE expert-parallel size of a MoE row; MoE TP
    takes the rest of TP. `moe_disable_finalize_fusion` disables the CUTLASS
    MoE FC2+finalize fusion in every role, because the fused finalize is not
    deterministic for top-k greater than 2 and the roles must produce
    identical greedy tokens.

    `model_kwargs` overrides checkpoint config values in every role, through
    `LLM(model_kwargs=...)`. `{"num_hidden_layers": N}` loads only the first
    `N` decoder layers of a checkpoint too large for the row's GPUs.

    `worker_timeout_s` replaces the `TRTLLM_MX_E2E_TIMEOUT_S` time limit of each
    role, for a row whose checkpoint takes longer to load.
    """

    model_env: str
    default_model_subdir: str
    repository_cache_prefix: str
    tp_size: int
    final_manifest_exempt_patterns: tuple[str, ...] = ()
    probe: str = "text"
    moe_ep_size: int = 1
    moe_disable_finalize_fusion: bool = False
    model_kwargs: Mapping[str, object] = field(default_factory=dict)
    worker_timeout_s: int | None = None

    def __post_init__(self) -> None:
        """Reject a probe that `mx_e2e_worker.py` does not implement, or an impossible MoE split."""
        if self.probe not in PROBES:
            raise ValueError(f"Unknown MX E2E probe {self.probe!r}; expected one of {PROBES}")
        if self.moe_ep_size < 1 or self.tp_size % self.moe_ep_size != 0:
            raise ValueError(
                f"MoE EP size {self.moe_ep_size} does not divide TP size {self.tp_size}"
            )
        if self.worker_timeout_s is not None and self.worker_timeout_s <= 0:
            raise ValueError(f"The worker time limit must be positive: {self.worker_timeout_s}")

    def timeout_s(self) -> int:
        """Return the time limit of each role of the row, in seconds."""
        if self.worker_timeout_s is not None:
            return self.worker_timeout_s
        return int(os.environ.get("TRTLLM_MX_E2E_TIMEOUT_S", "1200"))


@dataclass(frozen=True)
class MxRunLayout:
    """Where one test run keeps its worker outputs, logs, and manifests."""

    root: Path

    def output(self, role: str) -> Path:
        return self.root / f"{role}.json"

    def log(self, role: str) -> Path:
        return self.root / f"{role}.log"

    def transfer_logs(self, role: str) -> Path:
        return self.root / f"{role}-transfer-logs"

    @property
    def donor_ready(self) -> Path:
        return self.root / "donor.ready"

    @property
    def donor_stop(self) -> Path:
        return self.root / "donor.stop"

    @property
    def manifest_dir(self) -> Path:
        return self.root / "weight-manifests"

    @property
    def timing_path(self) -> Path:
        return self.root / "timing.json"


# --------------------------------------------------------------------------- #
# Prerequisites
# --------------------------------------------------------------------------- #


def qualification_required() -> bool:
    return os.environ.get("TRTLLM_MX_E2E_REQUIRED") == "1"


def skip_or_fail(message: str) -> NoReturn:
    if qualification_required():
        pytest.fail(message)
    pytest.skip(message)


def models_root() -> Path:
    """Return `LLM_MODELS_ROOT`, or the first existing well-known models root."""
    models_root_env = os.environ.get("LLM_MODELS_ROOT")
    if models_root_env:
        return Path(models_root_env).expanduser()
    root = Path("/home/scratch.trt_llm_data_ci/llm-models")
    if not root.exists():
        root = Path("/scratch.trt_llm_data/llm-models")
    return root


def resolve_model_path(case: MxE2ECase) -> Path:
    configured = os.environ.get(case.model_env)
    if configured:
        model_path = Path(configured).expanduser()
    else:
        model_path = models_root() / case.default_model_subdir

    if not model_path.is_dir():
        skip_or_fail(f"MX E2E model directory does not exist: {model_path}. Set {case.model_env}.")
    return model_path.absolute()


def probe_worker_args(case: MxE2ECase) -> tuple[str, ...]:
    """Return the `mx_e2e_worker.py` arguments that select the row's probe.

    Every role of a row gets the same arguments, so all roles use the same
    prompts and engine limits.
    """
    if case.probe == "text":
        return ()
    args = ["--probe", case.probe]
    test_data = models_root() / "multimodals" / "test_data"
    for file_name in IMAGE_PROBE_FILES:
        image_path = test_data / file_name
        if not image_path.is_file():
            skip_or_fail(f"MX E2E probe image does not exist: {image_path}. Set LLM_MODELS_ROOT.")
        args.extend(("--image", str(image_path.absolute())))
    return tuple(args)


def require_mx_environment(required_gpus: int) -> tuple[str, tuple[str, ...]]:
    mx_url = os.environ.get("MODEL_EXPRESS_URL")
    if not mx_url:
        skip_or_fail("MODEL_EXPRESS_URL must point to an isolated ModelExpress test service")
    assert mx_url is not None

    parsed_url = urlparse(mx_url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
        skip_or_fail(f"MODEL_EXPRESS_URL is invalid: {mx_url!r}")
    try:
        port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    except ValueError as error:
        skip_or_fail(f"MODEL_EXPRESS_URL is invalid: {mx_url!r}: {error}")
    deadline = time.monotonic() + 30
    while True:
        try:
            with socket.create_connection((parsed_url.hostname, port), timeout=1):
                break
        except OSError as error:
            if time.monotonic() >= deadline:
                skip_or_fail(f"ModelExpress service {mx_url!r} is unreachable: {error}")
            time.sleep(1)

    try:
        preflight = subprocess.run(
            [sys.executable, "-c", MX_PREFLIGHT_SCRIPT],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        skip_or_fail(f"ModelExpress/NIXL preflight timed out after {error.timeout} seconds")
    if preflight.returncode != 0:
        detail = (preflight.stdout + preflight.stderr).strip()
        skip_or_fail(f"ModelExpress/NIXL preflight failed: {detail}")
    version_lines = [
        line
        for line in preflight.stdout.splitlines()
        if line.startswith(_MODELEXPRESS_VERSION_PREFIX)
    ]
    if len(version_lines) != 1:
        skip_or_fail(f"ModelExpress preflight did not report its version: {preflight.stdout!r}")
    modelexpress_version = version_lines[0].removeprefix(_MODELEXPRESS_VERSION_PREFIX)
    try:
        parsed_modelexpress_version = Version(modelexpress_version)
    except InvalidVersion:
        skip_or_fail(f"ModelExpress client reported invalid version {modelexpress_version!r}")
    if parsed_modelexpress_version < MINIMUM_MODELEXPRESS_VERSION:
        skip_or_fail(
            f"Unsupported ModelExpress client version {modelexpress_version!r}; "
            f"requires >= {MINIMUM_MODELEXPRESS_VERSION}"
        )
    print(f"MX E2E client preflight passed: ModelExpress {modelexpress_version}")

    configured_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if configured_devices and configured_devices.strip().lower() != "all":
        gpu_ids = tuple(
            device.strip() for device in configured_devices.split(",") if device.strip()
        )
    else:
        gpu_ids = tuple(str(index) for index in range(torch.cuda.device_count()))
    if len(gpu_ids) < required_gpus:
        skip_or_fail(f"MX E2E requires {required_gpus} GPUs, but only {len(gpu_ids)} are visible")
    return mx_url, gpu_ids[:required_gpus]


# --------------------------------------------------------------------------- #
# Snapshots
# --------------------------------------------------------------------------- #


def checkpoint_files(model_path: Path) -> tuple[Path, ...]:
    return tuple(sorted(path for path in model_path.rglob("*") if path.is_file()))


# `ArtifactIdentity` of each snapshot file set this session hashed. See `_snapshot_identity`.
_SNAPSHOT_IDENTITIES: dict[
    tuple[Path, tuple[tuple[str, int, int | str], ...]], ArtifactIdentity
] = {}


def _snapshot_identity(
    model_path: Path,
    file_fingerprints: tuple[tuple[str, int, int | str], ...],
    identity_source: Path,
) -> ArtifactIdentity:
    """Hash the files of a donor snapshot once per session.

    `ArtifactIdentity.from_checkpoint` reads every byte of a local checkpoint,
    and several rows can share one, such as the Qwen3 MoE rows of one stage.
    `identity_source` is the directory whose identity names the snapshot.
    `file_fingerprints` holds the relative path, size, and modification time of
    every linked checkpoint file, and the size and content digest of every
    generated one, so a cached identity is reused only for an unchanged file set.
    """
    key = (model_path, file_fingerprints)
    if key not in _SNAPSHOT_IDENTITIES:
        _SNAPSHOT_IDENTITIES[key] = ArtifactIdentity.from_checkpoint(identity_source)
    return _SNAPSHOT_IDENTITIES[key]


def first_layers_checkpoint_files(
    model_path: Path, files: tuple[Path, ...], num_hidden_layers: int
) -> tuple[tuple[Path, ...], bytes]:
    """Select the files of a sharded SafeTensors checkpoint that its first decoder layers need.

    A load with `model_kwargs={"num_hidden_layers": N}` reads the tensors of
    the decoder layers below `N` and every tensor outside the decoder layers.
    The decoder layers are the tensors under `model.layers.`. The weight shards
    that hold none of these are left out; a kept shard can still hold tensors
    of later layers, which the load ignores.

    Args:
        model_path: Checkpoint directory with a `model.safetensors.index.json`.
        files: Every file of the checkpoint.
        num_hidden_layers: Number of leading decoder layers that the load builds.

    Returns:
        The files to keep, without the index, and the checkpoint's index
        restricted to the kept shards.

    Raises:
        ValueError: If a tensor belongs to a numbered layer outside
            `model.layers.`. Whether `num_hidden_layers` limits that stack is
            not known here, so its shards cannot be selected safely.
    """
    index_path = model_path / SAFETENSORS_INDEX
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    kept_shards = set()
    for tensor_name, shard in weight_map.items():
        layer = _DECODER_LAYER_PATTERN.match(tensor_name)
        if layer is None and _ANY_LAYER_PATTERN.search(tensor_name):
            raise ValueError(
                f"{index_path} maps {tensor_name!r}, a layer outside the `model.layers.` decoder "
                "stack, so the first decoder layers' shards cannot be selected; load the full "
                "checkpoint or teach `first_layers_checkpoint_files` that stack"
            )
        if layer is None or int(layer.group(1)) < num_hidden_layers:
            kept_shards.add(shard)
    kept_files = tuple(
        path
        for path in files
        if path.relative_to(model_path).as_posix() != SAFETENSORS_INDEX
        and (
            path.suffix.lower() not in WEIGHT_SUFFIXES
            or path.relative_to(model_path).as_posix() in kept_shards
        )
    )
    restricted_index = {
        **index,
        "weight_map": {
            tensor_name: shard for tensor_name, shard in weight_map.items() if shard in kept_shards
        },
    }
    return kept_files, (json.dumps(restricted_index, indent=2) + "\n").encode()


def build_canonical_snapshot(case: MxE2ECase, model_path: Path, run_dir: Path) -> Path:
    """Symlink the checkpoint into an HF-cache-shaped snapshot keyed by its `ArtifactIdentity`.

    When the row's `model_kwargs` limit `num_hidden_layers` and the checkpoint
    has a SafeTensors index, the snapshot holds only the files that those
    layers need (see `first_layers_checkpoint_files`), so neither the identity
    hash nor any role reads the other shards.
    """
    files = checkpoint_files(model_path)
    if not files:
        pytest.fail(f"MX E2E model directory is empty: {model_path}")
    if not any(path.suffix.lower() in WEIGHT_SUFFIXES for path in files):
        pytest.fail(f"MX E2E donor checkpoint contains no recognized weight files: {model_path}")

    generated_files: dict[str, bytes] = {}
    num_hidden_layers = case.model_kwargs.get("num_hidden_layers")
    if num_hidden_layers is not None and (model_path / SAFETENSORS_INDEX).is_file():
        files, generated_files[SAFETENSORS_INDEX] = first_layers_checkpoint_files(
            model_path, files, num_hidden_layers
        )

    run_id = uuid.uuid4().hex[:12]
    # The files are linked under a staging name first, and the directory takes
    # its identity as its name once that is known.
    staging = run_dir / "donor-hf-cache" / f"staging-{run_id}"
    for path in files:
        destination = staging / path.relative_to(model_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(path.resolve())
    for relative_path, content in generated_files.items():
        (staging / relative_path).write_bytes(content)
    file_fingerprints = tuple(
        (str(path.relative_to(model_path)), path.stat().st_size, path.stat().st_mtime_ns)
        for path in files
    ) + tuple(
        (relative_path, len(content), hashlib.sha256(content).hexdigest())
        for relative_path, content in generated_files.items()
    )
    # A snapshot of the whole checkpoint is named by the checkpoint directory's own
    # identity, which keeps a Hugging Face hub revision and rejects what
    # `ArtifactIdentity.from_checkpoint` rejects; a first-layers snapshot is named
    # by the identity of exactly its files.
    identity_source = staging if generated_files else model_path
    source_identity = _snapshot_identity(model_path, file_fingerprints, identity_source)
    repository_cache_name = f"{case.repository_cache_prefix}-{run_id}"
    snapshot = (
        run_dir / "donor-hf-cache" / repository_cache_name / "snapshots" / source_identity.digest
    )
    snapshot.parent.mkdir(parents=True)
    staging.rename(snapshot)
    return snapshot


def build_metadata_only_snapshot(donor_snapshot: Path, run_dir: Path) -> Path:
    """Copy every non-weight file of the donor snapshot; the receiver must transfer the rest."""
    repository_cache_name = donor_snapshot.parents[1].name
    revision = donor_snapshot.name
    receiver_snapshot = (
        run_dir / "receiver-hf-cache" / repository_cache_name / "snapshots" / revision
    )

    for path in checkpoint_files(donor_snapshot):
        if path.suffix.lower() in WEIGHT_SUFFIXES:
            continue
        destination = receiver_snapshot / path.relative_to(donor_snapshot)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination, follow_symlinks=True)

    if not (receiver_snapshot / "config.json").is_file():
        pytest.fail("The metadata-only MX receiver snapshot has no config.json")
    receiver_weights = tuple(
        path
        for path in checkpoint_files(receiver_snapshot)
        if path.suffix.lower() in WEIGHT_SUFFIXES
    )
    if receiver_weights:
        pytest.fail(f"The MX receiver snapshot unexpectedly contains weights: {receiver_weights}")
    return receiver_snapshot


# --------------------------------------------------------------------------- #
# Worker processes
# --------------------------------------------------------------------------- #


def worker_arguments(
    *,
    role: str,
    model_path: Path,
    tp_size: int,
    output_path: Path,
    mx_url: str | None = None,
    ready_file: Path | None = None,
    stop_file: Path | None = None,
    max_serve_seconds: int | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Return the `mx_e2e_worker.py` arguments of one role, without the interpreter and script."""
    args = [
        "--role",
        role,
        "--model",
        str(model_path),
        "--tp-size",
        str(tp_size),
        "--output",
        str(output_path),
    ]
    if mx_url is not None:
        args.extend(("--mx-url", mx_url))
    if ready_file is not None:
        args.extend(("--ready-file", str(ready_file)))
    if stop_file is not None:
        args.extend(("--stop-file", str(stop_file)))
    if max_serve_seconds is not None:
        args.extend(("--max-serve-seconds", str(max_serve_seconds)))
    args.extend(extra_args)
    return args


def worker_command(
    *,
    role: str,
    model_path: Path,
    tp_size: int,
    output_path: Path,
    mx_url: str | None = None,
    ready_file: Path | None = None,
    stop_file: Path | None = None,
    max_serve_seconds: int | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Return the command that runs one role on this node; see `worker_arguments`."""
    return [
        sys.executable,
        str(WORKER_PATH),
        *worker_arguments(
            role=role,
            model_path=model_path,
            tp_size=tp_size,
            output_path=output_path,
            mx_url=mx_url,
            ready_file=ready_file,
            stop_file=stop_file,
            max_serve_seconds=max_serve_seconds,
            extra_args=extra_args,
        ),
    ]


def model_worker_args(case: MxE2ECase) -> tuple[str, ...]:
    """Worker flags that apply a row's checkpoint config overrides identically to every role."""
    if not case.model_kwargs:
        return ()
    return ("--model-kwargs", json.dumps(dict(case.model_kwargs), sort_keys=True))


def moe_worker_args(case: MxE2ECase) -> tuple[str, ...]:
    """Worker flags that apply a row's MoE settings identically to every role."""
    args: list[str] = []
    if case.moe_ep_size != 1:
        args.extend(("--moe-ep-size", str(case.moe_ep_size)))
    if case.moe_disable_finalize_fusion:
        args.append("--moe-disable-finalize-fusion")
    return tuple(args)


def comparison_worker_args(case: MxE2ECase, *, cross_node: bool) -> tuple[str, ...]:
    """Worker flags that every role of a donor/receiver row gets.

    The roles share the probe, the MoE settings, the checkpoint config overrides and the
    exact-comparison settings. On one node, the donor and the receiver load the tactics that
    the baseline saves in the autotuner cache (`TLLM_AUTOTUNER_CACHE_PATH` in CI). That cache is
    local to the container of each node. So in a cross-node row no role tunes, and every
    tunable op uses its default tactic in all three roles.
    """
    return (
        "--exact-token-comparison",
        *(("--disable-autotuner",) if cross_node else ()),
        *probe_worker_args(case),
        *moe_worker_args(case),
        *model_worker_args(case),
    )


def mx_metadata_ports(tp_size: int) -> tuple[int, int]:
    """Return non-overlapping `(donor_port, receiver_port)` NIXL metadata base ports.

    `MX_METADATA_PORT` overrides the donor's base port; the receiver's range
    starts `tp_size` ports later so the two TP groups never collide.
    """
    donor_port = int(os.environ.get("MX_METADATA_PORT", str(DEFAULT_MX_METADATA_PORT)))
    return donor_port, donor_port + tp_size


def worker_environment(
    gpu_ids: tuple[str, ...],
    transfer_log_dir: Path,
    manifest_dir: Path | None = None,
    metadata_port: int | None = None,
) -> dict[str, str]:
    """Environment for a worker subprocess (set before any MPI/UCX import happens).

    `transfer_log_dir` is exported as `MX_TRANSFER_LOG_DIR`, which also raises
    the `modelexpress` logger to INFO so the RDMA completion records reach the
    worker log. `manifest_dir` enables the per-rank weight manifests; the
    worker forwards it, together with its role, to the executor rank processes
    through `LLM(env_overrides=...)`. `metadata_port` sets the NIXL base port
    of an MX role (see `mx_metadata_ports`).
    """
    environment = os.environ.copy()
    environment.update(
        worker_environment_overrides(gpu_ids, transfer_log_dir, manifest_dir, metadata_port)
    )
    if manifest_dir is None:
        environment.pop("MX_WEIGHT_MANIFEST_DIR", None)
    return environment


def worker_environment_overrides(
    gpu_ids: tuple[str, ...],
    transfer_log_dir: Path,
    manifest_dir: Path | None = None,
    metadata_port: int | None = None,
) -> dict[str, str]:
    """Return the variables that `worker_environment` sets on top of the pytest environment.

    A worker on a peer node gets these variables on top of the environment of
    its `mx_peer_agent.py`. The arguments are those of `worker_environment`.
    """
    transfer_log_dir.mkdir(parents=True, exist_ok=True)
    overrides = {
        "CUDA_VISIBLE_DEVICES": ",".join(gpu_ids),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MX_TRANSFER_LOG_DIR": str(transfer_log_dir),
        # NIXL's wheel bundles UCX. Keep OpenMPI's UCX-capable components
        # from loading the container UCX stack into the same process.
        # Exclusion rather than a component name for osc: pt2pt is gone in
        # Open MPI 5, and naming a survivor would break the same way again.
        # btl names components because the point is to keep btl/uct out, and
        # it has to say sm, not the vader this used to name: Open MPI 5 kept
        # the btl_vader_* parameters as synonyms but dropped the component,
        # and an unknown name in an include list is dropped without a word,
        # so vader silently left shared memory out and sent intra-node
        # traffic over tcp.
        "OMPI_MCA_pml": "ob1",
        "OMPI_MCA_osc": "^ucx",
        "OMPI_MCA_btl": "self,sm,tcp",
        "OMPI_MCA_coll": "^hcoll,ucc",
        "PYTHONUNBUFFERED": "1",
        "TLLM_LOG_LEVEL": "INFO",
    }
    if manifest_dir is not None:
        manifest_dir.mkdir(parents=True, exist_ok=True)
        overrides["MX_WEIGHT_MANIFEST_DIR"] = str(manifest_dir)
    if metadata_port is not None:
        overrides["MX_METADATA_PORT"] = str(metadata_port)
    return overrides


def log_tail(log_path: Path, lines: int = 120) -> str:
    if not log_path.exists():
        return "<log was not created>"
    return "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def run_worker(
    command: list[str], environment: dict[str, str], log_path: Path, timeout_s: int
) -> None:
    try:
        with (
            log_path.open("w", encoding="utf-8") as log_file,
            popen(
                command,
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                suppress_output_info=True,
            ) as process,
        ):
            returncode = process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        pytest.fail(f"MX E2E worker timed out: {' '.join(command)}\n{log_tail(log_path)}")
    if returncode == SELF_CHECK_FAILED_EXIT_CODE:
        pytest.fail(
            "MX receiver transfer self-check failed before eval (weights did not arrive "
            f"through MX P2P): {' '.join(command)}\n{log_tail(log_path)}"
        )
    if returncode != 0:
        pytest.fail(
            f"MX E2E worker exited with status {returncode}: "
            f"{' '.join(command)}\n{log_tail(log_path)}"
        )


def wait_for_donor(
    process: subprocess.Popen[bytes] | RemoteWorker,
    ready_file: Path,
    log_path: Path,
    timeout_s: int,
    started_at: float | None = None,
) -> None:
    """Wait until the donor publishes, and fail when it exits, logs a failure, or runs out of time.

    `started_at` is the `time.monotonic()` value at the donor's start, so that
    the time limit also counts the time before this call. Without it, the time
    limit starts now. The limit guards against a donor that never publishes, so
    a donor that published before this call passes, also after its time limit.
    """
    deadline = (time.monotonic() if started_at is None else started_at) + timeout_s
    log_offset = 0
    failure_window = b""
    while not ready_file.exists():
        returncode = process.poll()
        if returncode is not None:
            pytest.fail(
                f"MX donor exited before publication with status {returncode}\n{log_tail(log_path)}"
            )
        if log_path.exists():
            with log_path.open("rb") as log_file:
                log_file.seek(log_offset)
                failure_window += log_file.read()
                log_offset = log_file.tell()
        if any(marker in failure_window for marker in DONOR_PROCESS_FAILURE_MARKERS):
            pytest.fail(f"MX donor worker failed before publication\n{log_tail(log_path)}")
        failure_window = failure_window[-DONOR_PROCESS_FAILURE_OVERLAP:]
        if time.monotonic() >= deadline:
            pytest.fail(f"MX donor did not become ready within {timeout_s}s\n{log_tail(log_path)}")
        time.sleep(0.5)
    # A donor serves until its stop file appears. One that ended after it published, for example
    # while the baseline ran, would otherwise show up only as a failed receiver.
    returncode = process.poll()
    if returncode is not None:
        pytest.fail(
            f"MX donor exited after publication with status {returncode}\n{log_tail(log_path)}"
        )


# Time that a donor gets to exit after its stop file appears.
DONOR_STOP_TIMEOUT_S = 120.0


def stop_donor(process: subprocess.Popen[bytes] | RemoteWorker, stop_file: Path) -> int:
    """Stop the donor through its stop file, kill it if it does not exit in time, and return its status.

    The stop file comes before any check of the process, because the check of a
    remote worker can fail while the donor still runs. A remote donor sees its
    stop file, and pytest sees the agent's report of its exit, through the shared
    filesystem, so it gets `PEER_FS_DELAY_S` more for each of the two.
    """
    stop_file.write_text("stop\n", encoding="utf-8")
    returncode = process.poll()
    if returncode is not None:
        return returncode
    timeout = DONOR_STOP_TIMEOUT_S
    if isinstance(process, RemoteWorker):
        timeout += 2 * PEER_FS_DELAY_S
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if isinstance(process, RemoteWorker):
            process.kill()
        else:
            cleanup_process_tree(process, has_session=True)
        return process.wait(timeout=30)


@dataclass
class DonorHandle:
    """The running donor process; `returncode` is filled in when the session ends.

    `started_at` is the `time.monotonic()` value at the donor's start, or for a
    donor on the peer node, at its request.
    """

    process: subprocess.Popen[bytes] | RemoteWorker
    returncode: int | None = None
    started_at: float = field(default_factory=time.monotonic)


@contextmanager
def donor_session(
    *,
    command: list[str],
    environment: dict[str, str],
    log_path: Path,
    ready_file: Path,
    stop_file: Path,
    timeout_s: int,
) -> Iterator[DonorHandle]:
    """Start the donor, wait until it has published, and always stop it afterwards."""
    with (
        log_path.open("w", encoding="utf-8") as log_file,
        popen(
            command,
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            suppress_output_info=True,
        ) as process,
    ):
        handle = DonorHandle(process)
        try:
            wait_for_donor(process, ready_file, log_path, timeout_s)
            yield handle
        finally:
            handle.returncode = stop_donor(process, stop_file)


# --------------------------------------------------------------------------- #
# Workers on a peer node
# --------------------------------------------------------------------------- #

# Names the spool directory of the `mx_peer_agent.py` that runs on the peer node.
PEER_DIR_ENV = "MX_E2E_PEER_DIR"
# The job starts the agent before pytest, after the install on both nodes. The time covers the
# start of the peer step and the delay of the shared filesystem.
PEER_AGENT_START_TIMEOUT_S = 300
# The agent is lost when its heartbeat counter stays the same for this long.
PEER_HEARTBEAT_STALE_S = 120.0
# Where a failure of the peer node is logged.
_PEER_LOG_HINT = "see model_express_services/peer.log in the stage results"
# Time for the agent to stop a worker: its own grace period, and time to report the stop.
PEER_KILL_TIMEOUT_S = TERMINATE_GRACE_S + 90.0
# The longest time that a file written on one node can stay invisible on the other node. An NFS
# client can show a stale directory view for up to acdirmax seconds, 60 by default.
PEER_FS_DELAY_S = 60.0
_UNSAFE_REQUEST_ID_CHARACTERS = re.compile(r"[^A-Za-z0-9._-]")


@dataclass(frozen=True)
class PeerAgentInfo:
    """The `mx_peer_agent.py` of the peer node, as its `agent.json` describes it."""

    spool: Path
    host: str
    gpu_ids: tuple[str, ...]

    def new_run_dir(self, case_id: str) -> Path:
        """Make a run directory in the spool, so that both nodes can read and write it.

        The spool is not a `model_express*` folder of the job workspace, because
        CI copies those folders back with `scp -r`, which follows the snapshot links.
        """
        run_dir = self.spool / "runs" / f"{case_id}-{uuid.uuid4().hex[:8]}"
        run_dir.mkdir(parents=True)
        return run_dir


def _peer_stop_reason(spool: Path) -> str | None:
    """Say why no `mx_peer_agent.py` serves `spool`, or return None while one can.

    The agent writes `agent.exit` when it stops. The CI job writes `peer_step.exit` when the
    job step that runs the agent ends, also when the step fails before the agent starts.
    """
    if (spool / "agent.exit").exists():
        return f"The mx_peer_agent.py of {spool} stopped; {_PEER_LOG_HINT}"
    step_exit = spool / "peer_step.exit"
    if step_exit.exists():
        status = step_exit.read_text(encoding="utf-8").strip()
        return f"The peer job step of {spool} ended with status {status}; {_PEER_LOG_HINT}"
    return None


class _PeerHeartbeat:
    """Detect a lost `mx_peer_agent.py`: one that stopped, or whose heartbeat counter stops changing.

    Each node has its own clock, so the check does not compare the times of two
    nodes. It measures on this node how long the counter stays the same.
    """

    def __init__(self, spool: Path) -> None:
        self.spool = spool
        self.value: str | None = None
        # The clock starts at the first check, which can come long after the request: a
        # baseline run can come between them.
        self.changed_at: float | None = None

    def check(self) -> None:
        reason = _peer_stop_reason(self.spool)
        if reason is not None:
            pytest.fail(reason)
        try:
            value = (self.spool / "agent.heartbeat").read_text(encoding="utf-8")
        except OSError:
            value = None
        now = time.monotonic()
        if self.changed_at is None or value != self.value:
            self.value = value
            self.changed_at = now
        elif now - self.changed_at > PEER_HEARTBEAT_STALE_S:
            pytest.fail(
                f"The mx_peer_agent.py of {self.spool} sent no heartbeat for "
                f"{PEER_HEARTBEAT_STALE_S:.0f}s; {_PEER_LOG_HINT}"
            )


def connect_peer_agent(required_gpus: int) -> PeerAgentInfo:
    """Wait for the `mx_peer_agent.py` of `MX_E2E_PEER_DIR`, and check that it has enough GPUs.

    Without `MX_E2E_PEER_DIR`, or when the agent does not start, the test
    skips, or fails under `TRTLLM_MX_E2E_REQUIRED=1`.
    """
    spool_value = os.environ.get(PEER_DIR_ENV)
    if not spool_value:
        skip_or_fail(f"{PEER_DIR_ENV} must name the spool of an mx_peer_agent.py on another node")
    assert spool_value is not None
    spool = Path(spool_value)
    agent_path = spool / "agent.json"
    deadline = time.monotonic() + PEER_AGENT_START_TIMEOUT_S
    while not agent_path.is_file():
        reason = _peer_stop_reason(spool)
        if reason is not None:
            skip_or_fail(f"{reason} before the agent published agent.json")
        if time.monotonic() >= deadline:
            skip_or_fail(
                f"No mx_peer_agent.py started in {spool} within {PEER_AGENT_START_TIMEOUT_S}s"
            )
        time.sleep(1)
    agent = json.loads(agent_path.read_text(encoding="utf-8"))
    info = PeerAgentInfo(
        spool=spool,
        host=str(agent["host"]),
        gpu_ids=tuple(str(gpu_id) for gpu_id in agent["gpu_ids"]),
    )
    _PeerHeartbeat(spool).check()
    # Only a new connection reads this file. A running request ends with its own exit status.
    failed_path = spool / "agent.failed"
    if failed_path.exists():
        skip_or_fail(
            f"The mx_peer_agent.py of {spool} rejects new requests: "
            f"{failed_path.read_text(encoding='utf-8').strip()}; {_PEER_LOG_HINT}"
        )
    # A pytest process that a time limit ended can leave a request behind. Its donor would hold
    # the GPUs of the peer node, so the agent stops it or cancels it now.
    for request_path in (spool / "requests").glob("*.json"):
        if not (spool / "status" / f"{request_path.stem}.exit").exists():
            print(f"MX E2E requests the end of the earlier request {request_path.stem}")
            write_atomic(spool / "status" / f"{request_path.stem}.kill", "kill\n")
    if len(info.gpu_ids) < required_gpus:
        skip_or_fail(
            f"MX E2E requires {required_gpus} GPUs on the peer node {info.host}, but its "
            f"mx_peer_agent.py sees {len(info.gpu_ids)}"
        )
    print(f"MX E2E peer agent on {info.host} with GPUs {info.gpu_ids}")
    return info


class RemoteWorker:
    """A worker that the `mx_peer_agent.py` of the peer node runs.

    It has the `subprocess.Popen` calls that the donor helpers use: `poll`,
    `wait`, `kill` and `returncode`. Unlike `Popen.kill`, `kill` waits until the
    agent reports the end of the worker, and fails the test after
    `PEER_KILL_TIMEOUT_S`. A lost agent fails the test, after a request to stop
    the worker that the agent carries out if it recovers.
    """

    def __init__(
        self,
        agent: PeerAgentInfo,
        request_name: str,
        args: Sequence[str],
        environment: Mapping[str, str],
        log_path: Path,
    ) -> None:
        self.agent = agent
        self.request_id = (
            f"{_UNSAFE_REQUEST_ID_CHARACTERS.sub('_', request_name)}-{uuid.uuid4().hex[:8]}"
        )
        self.args = list(args)
        self.returncode: int | None = None
        self._heartbeat = _PeerHeartbeat(agent.spool)
        request = {"args": self.args, "env": dict(environment), "log": str(log_path)}
        write_atomic(
            agent.spool / "requests" / f"{self.request_id}.json", json.dumps(request) + "\n"
        )
        print(f"MX E2E requested {self.request_id} from the peer agent on {agent.host}")

    def _status_path(self, suffix: str) -> Path:
        return self.agent.spool / "status" / f"{self.request_id}.{suffix}"

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        exit_path = self._status_path("exit")
        if not exit_path.is_file():
            try:
                self._heartbeat.check()
            except pytest.fail.Exception:
                # The agent can recover, so the worker's end is requested before the test fails.
                self._request_kill()
                raise
            return None
        status = json.loads(exit_path.read_text(encoding="utf-8"))
        if status["error"] is not None:
            pytest.fail(
                f"The mx_peer_agent.py on {self.agent.host} reported an error for "
                f"{self.request_id}: {status['error']}; {_PEER_LOG_HINT}"
            )
        self.returncode = int(status["returncode"])
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        while (returncode := self.poll()) is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.args, timeout)
            time.sleep(0.5)
        return returncode

    def _request_kill(self) -> None:
        """Ask the agent to stop the worker's session, or to cancel a request that it has not started."""
        try:
            write_atomic(self._status_path("kill"), "kill\n")
        except OSError as error:
            print(f"MX E2E could not request the end of {self.request_id}: {error}")

    def kill(self) -> None:
        """Ask the agent to stop the worker's session, and wait until it reports the worker's end.

        Processes of the session that survive SIGKILL do not change that report; the agent
        rejects the later requests instead.
        """
        self._request_kill()
        try:
            self.wait(timeout=PEER_KILL_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"The mx_peer_agent.py on {self.agent.host} did not stop {self.request_id} "
                f"within {PEER_KILL_TIMEOUT_S:.0f}s"
            )


@contextmanager
def remote_donor(
    *,
    agent: PeerAgentInfo,
    request_name: str,
    args: Sequence[str],
    environment: Mapping[str, str],
    log_path: Path,
    stop_file: Path,
) -> Iterator[DonorHandle]:
    """Start the donor on the peer node, and always stop it afterwards.

    Unlike `donor_session`, this does not wait for the donor to publish, so
    other work, such as the HF baseline, can run while the donor loads. Call
    `wait_for_donor` with the handle's `started_at` before the receiver starts,
    so that the donor's time limit counts from its start. `environment` holds
    the variables of `worker_environment_overrides`.
    """
    process = RemoteWorker(agent, request_name, args, environment, log_path)
    handle = DonorHandle(process)
    try:
        yield handle
    finally:
        handle.returncode = stop_donor(process, stop_file)


# --------------------------------------------------------------------------- #
# Payloads and transfer evidence
# --------------------------------------------------------------------------- #


def load_payload(output_path: Path) -> dict[str, object]:
    if not output_path.is_file():
        pytest.fail(f"MX E2E worker wrote no payload: {output_path}")
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        pytest.fail(f"MX E2E worker produced an invalid payload: {payload!r}")
    return payload


def collect_available_payloads(layout: MxRunLayout) -> dict[str, dict[str, object]]:
    """Best-effort payloads of the roles that left a readable output file.

    Used for the timing report from the cleanup path, so a role that never
    finished is simply absent instead of failing the report.
    """
    payloads: dict[str, dict[str, object]] = {}
    for role in ROLES:
        path = layout.output(role)
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            # `ValueError` covers truncated JSON and undecodable bytes alike.
            print(f"MX E2E timing: ignoring unreadable payload {path}: {error}")
            continue
        if isinstance(payload, dict):
            payloads[role] = payload
    return payloads


def assert_probe_payload(
    payload: Mapping[str, object],
    *,
    role: str,
    min_prompts: int = MIN_PROBE_PROMPTS,
    min_new_tokens: int = MIN_PROBE_NEW_TOKENS,
) -> list[list[int]]:
    """Validate the widened behavioral probe of one role and return its token IDs."""
    token_ids = payload.get("token_ids")
    if not isinstance(token_ids, list) or not token_ids or not all(token_ids):
        pytest.fail(f"MX E2E {role} produced invalid token IDs: {payload}")
    prompt_count = payload.get("prompt_count")
    max_new_tokens = payload.get("max_new_tokens")
    assert prompt_count == len(token_ids) >= min_prompts, (
        f"MX E2E {role} generated {len(token_ids)} sequences for {prompt_count} prompts; "
        f"expected at least {min_prompts}"
    )
    assert isinstance(max_new_tokens, int) and max_new_tokens >= min_new_tokens, (
        f"MX E2E {role} reports max_new_tokens={max_new_tokens}; expected at least {min_new_tokens}"
    )
    short = [len(ids) for ids in token_ids if len(ids) != max_new_tokens]
    assert not short, (
        f"MX E2E {role} produced sequences of lengths {short}; every sequence must have exactly "
        f"{max_new_tokens} tokens (end_id=-1)"
    )
    return token_ids


def assert_transfer_evidence(case: MxE2ECase, receiver_log_path: Path) -> None:
    """Authoritative post-check that the receiver's weights arrived through MX P2P.

    The receiver log must hold exactly one non-empty `RDMA transfer complete`
    record per TP rank and no fallback marker (see `mx_evidence`).
    """
    receiver_log = receiver_log_path.read_text(encoding="utf-8", errors="replace")
    problems = check_receiver_log(receiver_log, case.tp_size)
    if problems:
        pytest.fail(
            "MX receiver transfer evidence is incomplete:\n- "
            + "\n- ".join(problems)
            + f"\nReceiver log tail:\n{log_tail(receiver_log_path)}"
        )


def mx_transfer_upper_bound(manifest: WeightManifest) -> tuple[int, int]:
    """Return the most tensors and bytes ModelExpress can move for one rank's manifest.

    ModelExpress registers one tensor per distinct parameter data pointer and
    no buffers. Non-empty parameters that view one storage at the same offset,
    such as a tied LM head and its token-embedding table, are one view and
    count once, at the largest of their sizes, because ModelExpress registers
    whichever of them comes first in module order. Two cases can count more
    than ModelExpress registers, so the result bounds the transfer from above:
    empty parameters, which count once each but can share the null data
    pointer, and parameters of different dtypes that start at one address,
    which count once per dtype.
    """
    storage_of = {fqn: index for index, group in enumerate(manifest.alias_groups) for fqn in group}
    views: dict[tuple[object, ...], int] = {}
    for entry in manifest.entries:
        if entry.kind != "param":
            continue
        storage = storage_of.get(entry.fqn, entry.fqn) if entry.nbytes else entry.fqn
        view = (storage, entry.dtype, entry.storage_offset)
        views[view] = max(views.get(view, 0), entry.nbytes)
    return len(views), sum(views.values())


_TIED_EMBEDDING_MODEL_ENVS = frozenset({"TRTLLM_MX_QWEN3_TIED_MODEL"})
_TIED_LM_HEAD_FQN = "lm_head.weight"
_TIED_EMBED_TOKENS_FQN = "model.embed_tokens.weight"
_TIED_EMBEDDING_WEIGHTS = frozenset({_TIED_LM_HEAD_FQN, _TIED_EMBED_TOKENS_FQN})


def _has_tied_lm_head_and_embedding(manifest: WeightManifest) -> bool:
    """Return whether `manifest` records identical parameter views for the LM head and embedding."""
    if not any(_TIED_EMBEDDING_WEIGHTS.issubset(group) for group in manifest.alias_groups):
        return False
    params = manifest.entries_by_fqn(("param",))
    lm_head = params.get(_TIED_LM_HEAD_FQN)
    embed_tokens = params.get(_TIED_EMBED_TOKENS_FQN)
    if lm_head is None or embed_tokens is None or lm_head.nbytes == 0:
        return False
    return (
        lm_head.dtype == embed_tokens.dtype
        and lm_head.shape == embed_tokens.shape
        and lm_head.stride == embed_tokens.stride
        and lm_head.storage_offset == embed_tokens.storage_offset
    )


def assert_transfer_within_manifests(
    case: MxE2ECase,
    receiver_log_path: Path,
    manifests: Mapping[ManifestKey, WeightManifest],
) -> None:
    """Require no receiver rank's RDMA record to move more than its distinct parameter views.

    Run after `assert_transfer_evidence`, which guarantees one record per rank.
    A storage that several parameters share must cross the wire once.
    For tied-embedding rows, each receiver transfer manifest must record identical
    parameter views of one storage for `lm_head.weight` and `model.embed_tokens.weight`
    before the bound applies.
    """
    if case.model_env in _TIED_EMBEDDING_MODEL_ENVS:
        untied_ranks = [
            rank
            for rank in range(case.tp_size)
            if not _has_tied_lm_head_and_embedding(manifests[("transfer", "receiver", rank)])
        ]
        if untied_ranks:
            pytest.fail(
                "MX tied-embedding case did not transfer a tied LM head and token embedding on "
                f"receiver rank(s) {untied_ranks}"
            )
    transfers = rdma_transfers_by_rank(
        receiver_log_path.read_text(encoding="utf-8", errors="replace")
    )
    problems = []
    for rank in range(case.tp_size):
        tensor_count, total_bytes = mx_transfer_upper_bound(
            manifests[("transfer", "receiver", rank)]
        )
        (record,) = transfers[rank]
        # ModelExpress logs the size in GB rounded to two decimals.
        if record.tensor_count > tensor_count or record.size_gb > total_bytes / 1e9 + 0.0051:
            problems.append(
                f"rank {rank} moved {record.tensor_count} tensors, {record.size_gb} GB; its "
                f"transfer manifest has at most {tensor_count} distinct parameter views, "
                f"{total_bytes / 1e9:.4f} GB"
            )
    if problems:
        pytest.fail(
            "MX receiver moved more than its transfer manifest holds:\n- " + "\n- ".join(problems)
        )


# --------------------------------------------------------------------------- #
# Weight manifests
# --------------------------------------------------------------------------- #


def _validated_roles(roles: Sequence[str]) -> tuple[str, ...]:
    """Return `roles` in `ROLES` order; both MX roles are always required."""
    unknown = sorted(set(roles) - set(ROLES))
    missing_mx = sorted(set(MX_ROLES) - set(roles))
    if unknown or missing_mx or len(set(roles)) != len(roles):
        raise ValueError(
            f"Manifest roles must be distinct, drawn from {ROLES}, and include {MX_ROLES}; "
            f"got {tuple(roles)}"
        )
    return tuple(role for role in ROLES if role in roles)


def collect_weight_manifests(
    manifest_dir: Path, case: MxE2ECase, roles: Sequence[str] = ROLES
) -> dict[ManifestKey, WeightManifest]:
    """Load every manifest of a run and require the exact expected (family, role, rank) set.

    `roles` names the worker roles the run launched. Tests without an HF
    baseline, such as the accuracy canaries, pass `MX_ROLES`; a manifest from
    any other role then fails as unexpected.
    """
    roles = _validated_roles(roles)
    if not manifest_dir.is_dir():
        pytest.fail(f"No weight manifests were written: {manifest_dir} does not exist")
    manifests: dict[ManifestKey, WeightManifest] = {}
    for path in sorted(manifest_dir.iterdir()):
        match = WEIGHT_MANIFEST_FILE_PATTERN.match(path.name) if path.is_file() else None
        if match is None:
            pytest.fail(f"Unexpected entry in the weight manifest directory: {path}")
        key: ManifestKey = (match["family"], match["role"], int(match["rank"]))
        manifest = load_weight_manifest(path)
        context = manifest.context
        assert (context.get("family"), context.get("role"), context.get("rank")) == key, (
            f"Weight manifest {path.name} carries context {context} that differs from its name"
        )
        if key[0] == "final":
            assert context.get("world_size") == case.tp_size, (
                f"Weight manifest {path.name} reports world_size={context.get('world_size')}; "
                f"expected {case.tp_size}"
            )
        manifests[key] = manifest

    expected_keys = {("final", role, rank) for role in roles for rank in range(case.tp_size)}
    expected_keys |= {("transfer", role, rank) for role in MX_ROLES for rank in range(case.tp_size)}
    missing = sorted(expected_keys - manifests.keys())
    unexpected = sorted(manifests.keys() - expected_keys)
    if missing or unexpected:
        pytest.fail(
            "Weight manifest set differs from the expected (family, role, rank) keys: "
            f"absent={missing}, extra={unexpected}. An HF baseline never reaches an MX transfer "
            "boundary, so a transfer manifest for it means the roles are misconfigured."
        )
    return manifests


def collect_available_manifests(manifest_dir: Path) -> dict[ManifestKey, WeightManifest]:
    """Best-effort manifests of a run for the timing report.

    Unlike `collect_weight_manifests`, this never fails: files that do not
    follow the manifest naming, do not parse, or parse into something that is
    not a manifest are reported and skipped. This runs from the test's cleanup
    path, so it must never replace the failure that brought the run down.
    """
    manifests: dict[ManifestKey, WeightManifest] = {}
    if not manifest_dir.is_dir():
        return manifests
    for path in sorted(manifest_dir.iterdir()):
        match = WEIGHT_MANIFEST_FILE_PATTERN.match(path.name) if path.is_file() else None
        if match is None:
            continue
        try:
            manifest = load_weight_manifest(path)
        except (OSError, TypeError, ValueError, KeyError) as error:
            # `TypeError`: valid JSON that is not an object (for example `[]`);
            # `KeyError`: an object without the manifest keys; `ValueError`:
            # malformed JSON or a stale whole-manifest digest.
            print(f"MX E2E timing: ignoring unreadable manifest {path}: {error}")
            continue
        manifests[(match["family"], match["role"], int(match["rank"]))] = manifest
    return manifests


def _manifest_diff(
    expected: WeightManifest,
    actual: WeightManifest,
    expected_label: str,
    actual_label: str,
    *,
    kinds: Sequence[str] = ("param", "buffer"),
    exempt_patterns: Sequence[str] = (),
) -> WeightManifestDiff:
    diff = compare_weight_manifests(expected, actual, kinds=kinds, exempt_patterns=exempt_patterns)
    if diff.exempted_digest_diffs:
        print(
            f"MX E2E manifest: exempted digest differences {expected_label} vs {actual_label}: "
            f"{list(diff.exempted_digest_diffs)}"
        )
    return diff


def _assert_manifests_equal(
    expected: WeightManifest,
    actual: WeightManifest,
    expected_label: str,
    actual_label: str,
    *,
    kinds: Sequence[str] = ("param", "buffer"),
    exempt_patterns: Sequence[str] = (),
) -> None:
    diff = _manifest_diff(
        expected,
        actual,
        expected_label,
        actual_label,
        kinds=kinds,
        exempt_patterns=exempt_patterns,
    )
    if not diff.is_empty:
        pytest.fail(diff.describe(expected_label, actual_label))


def _final_tier_disagreement(
    diffs: Mapping[tuple[str, str], WeightManifestDiff],
    roles: Sequence[str],
    rank: int,
    *,
    limit: int = 20,
) -> str:
    """Name, per tensor, the final-tier role that differs from the two others.

    A tensor differs between two roles when their diff lists it, so the
    exemptions and the digest, metadata, and missing-tensor checks are those of
    the comparison. With three roles, a tensor that only the two pairs of one
    role list belongs to that role. Receiver parameters are the donor's
    transferred bytes, so a baseline that differs from the donor and the receiver
    on a parameter can mean a bad baseline load or a bad donor load; the line
    says so. Returns an empty string with fewer than three roles or no differing
    tensor.
    """
    if len(roles) < 3:
        return ""
    pairs_by_fqn: dict[str, set[tuple[str, str]]] = {}
    kind_by_fqn: dict[str, str] = {}
    for pair, diff in diffs.items():
        differing = {
            *diff.digest_diffs,
            *diff.missing_in_actual,
            *diff.unexpected_in_actual,
            *(item[0] for item in diff.metadata_diffs),
        }
        for fqn in differing:
            pairs_by_fqn.setdefault(fqn, set()).add(pair)
            entry = diff.expected_entries.get(fqn) or diff.actual_entries.get(fqn)
            if entry is not None:
                kind_by_fqn[fqn] = entry.kind
    lines: list[str] = []
    for fqn in sorted(pairs_by_fqn):
        pairs = pairs_by_fqn[fqn]
        if len(pairs) == len(diffs):
            lines.append(f"  {fqn}: no two roles agree")
            continue
        if len(pairs) == 1:
            ((left, right),) = pairs
            lines.append(f"  {fqn}: differs only between {left} and {right}")
            continue
        odd = next(role for role in roles if all(role in pair for pair in pairs))
        others = " and ".join(role for role in roles if role != odd)
        line = f"  {fqn}: {odd} differs from {others}"
        if odd == "baseline" and kind_by_fqn.get(fqn) == "param":
            line += (
                " (receiver parameters are the donor's transferred bytes, so a bad donor "
                "load reads the same)"
            )
        lines.append(line)
    if not lines:
        return ""
    if len(lines) > limit:
        lines = [*lines[:limit], f"  ... and {len(lines) - limit} more"]
    return f"\n roles that disagree with the others on rank {rank}:\n" + "\n".join(lines)


def assert_weight_manifests(
    case: MxE2ECase,
    manifests: Mapping[ManifestKey, WeightManifest],
    roles: Sequence[str] = ROLES,
) -> None:
    """Enforce the transfer and final manifest tiers of one run.

    Transfer tier: donor-at-publish and receiver-at-receive parameters are
    byte-identical, never exempted. Final tier: every launched role is
    pairwise byte-identical after finalization, honoring only the row's
    `final_manifest_exempt_patterns`; a failure reports every differing pair
    and, with three roles, the role that differs from the two others. The
    per-role context checks (load path, preloaded flag, transfer boundary)
    apply to every launched role; `roles` must match the value given to
    `collect_weight_manifests`.
    """
    roles = _validated_roles(roles)

    def context(family: str, role: str, rank: int) -> Mapping[str, object]:
        return manifests[(family, role, rank)].context

    final_pairs = tuple(
        (expected, actual)
        for expected, actual in FINAL_TIER_PAIRS
        if expected in roles and actual in roles
    )
    for rank in range(case.tp_size):
        if "baseline" in roles:
            assert context("final", "baseline", rank).get("checkpoint_format") == "HF"
        for role in MX_ROLES:
            assert context("final", role, rank).get("checkpoint_format") == "MX"
        assert context("final", "donor", rank).get("weights_preloaded") is False, (
            "The donor must load from disk, not from a preloaded MX source"
        )
        assert context("final", "receiver", rank).get("weights_preloaded") is True, (
            "The receiver must report preloaded (P2P) weights"
        )
        assert context("transfer", "donor", rank).get("boundary") == "donor_publish"
        assert context("transfer", "receiver", rank).get("boundary") == "receiver_p2p_success"

        _assert_manifests_equal(
            manifests[("transfer", "donor", rank)],
            manifests[("transfer", "receiver", rank)],
            f"donor@publish rank{rank}",
            f"receiver@receive rank{rank}",
            kinds=TRANSFER_TIER_KINDS,
        )
        diffs = {
            (expected_role, actual_role): _manifest_diff(
                manifests[("final", expected_role, rank)],
                manifests[("final", actual_role, rank)],
                f"{expected_role}@final rank{rank}",
                f"{actual_role}@final rank{rank}",
                exempt_patterns=case.final_manifest_exempt_patterns,
            )
            for expected_role, actual_role in final_pairs
        }
        failing = [
            diff.describe(f"{expected_role}@final rank{rank}", f"{actual_role}@final rank{rank}")
            for (expected_role, actual_role), diff in diffs.items()
            if not diff.is_empty
        ]
        if failing:
            pytest.fail("\n".join(failing) + _final_tier_disagreement(diffs, roles, rank))


# Routed-expert weights of the CUTLASS MoE backend: unquantized, or FP8 block-scale
# on SM90, the MoE layouts that `assert_moe_partition` knows. Both are
# `[experts, rows, columns]`; the FP8 block scales beside them are not checked.
_ROUTED_EXPERT_SUFFIXES = (".w3_w1_weight", ".w2_weight")
# Config keys that name the routed-expert count: Qwen MoE configs use
# `num_experts`, and DeepSeek-style configs use `n_routed_experts`.
_ROUTED_EXPERT_COUNT_KEYS = ("num_experts", "n_routed_experts")


def _moe_config_section(config: Mapping[str, object]) -> tuple[Mapping[str, object], str] | None:
    """Return the config section that names the routed-expert count, and that key.

    A vision-language checkpoint keeps its language model's settings in a nested
    `text_config`, so the count is looked up there after the top level. Returns
    `None` when neither names a routed-expert count.
    """
    text_config = config.get("text_config")
    sections = (config, text_config) if isinstance(text_config, Mapping) else (config,)
    for section in sections:
        for key in _ROUTED_EXPERT_COUNT_KEYS:
            if key in section:
                return section, key
    return None


def assert_moe_partition(
    case: MxE2ECase,
    manifests: Mapping[ManifestKey, WeightManifest],
    model_path: Path,
    roles: Sequence[str] = ROLES,
) -> None:
    """Check from the final manifests that every rank realized the row's MoE partition.

    The output and manifest comparisons hold for any partition that all roles
    share, so a MoE row whose `moe_ep_size` never reached the model would still
    pass them. With MoE EP size `ep` and MoE TP size `tp_size // ep`, each rank
    holds `num_experts // ep` routed experts; `w3_w1_weight` stacks
    `2 * moe_intermediate_size // (tp_size // ep)` rows of `hidden_size`, and
    `w2_weight` holds `moe_intermediate_size // (tp_size // ep)` columns. These
    keys come from the config section that names the routed-expert count:
    `num_experts` or DeepSeek's `n_routed_experts`, at the top level or in a
    nested `text_config`. A checkpoint whose config names no routed-expert
    count and whose manifests hold no routed-expert tensors is dense and needs
    no check. Any other MoE config or routed-expert layout fails with a request
    to extend this check rather than with a partition mismatch.
    """
    roles = _validated_roles(roles)
    realized = {
        (role, rank): {
            fqn: entry.shape
            for fqn, entry in manifests[("final", role, rank)].entries_by_fqn().items()
            if fqn.endswith(_ROUTED_EXPERT_SUFFIXES)
        }
        for role in roles
        for rank in range(case.tp_size)
    }
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    moe_section = _moe_config_section(config)
    if moe_section is None:
        assert not any(realized.values()), (
            "The final manifests hold routed-expert tensors, but the checkpoint config names no "
            "routed-expert count (`num_experts` or `n_routed_experts`); teach "
            "`assert_moe_partition` this MoE config"
        )
        return
    moe_config, expert_count_key = moe_section
    # The expected shapes come from these keys, next to the routed-expert count.
    missing_keys = [
        key for key in ("moe_intermediate_size", "hidden_size") if key not in moe_config
    ]
    assert not missing_keys, (
        f"The MoE checkpoint config has no {missing_keys}; teach `assert_moe_partition` this "
        "MoE config"
    )
    unknown_layout = sorted(
        fqn for shapes in realized.values() for fqn, shape in shapes.items() if len(shape) != 3
    )
    assert not unknown_layout, (
        f"`{unknown_layout[0]}` is not a 3-D `[experts, rows, columns]` tensor of the "
        "CUTLASS MoE backend; teach `assert_moe_partition` this MoE layout"
    )

    moe_tp_size = case.tp_size // case.moe_ep_size
    num_experts = moe_config[expert_count_key]
    intermediate_size = moe_config["moe_intermediate_size"]
    assert num_experts % case.moe_ep_size == 0 and intermediate_size % moe_tp_size == 0, (
        f"MoE EP {case.moe_ep_size} x MoE TP {moe_tp_size} does not divide {num_experts} experts "
        f"of intermediate size {intermediate_size}"
    )
    local_experts = num_experts // case.moe_ep_size
    local_intermediate = intermediate_size // moe_tp_size
    hidden_size = moe_config["hidden_size"]
    w3_w1_suffix, w2_suffix = _ROUTED_EXPERT_SUFFIXES
    expected_shapes = {
        w3_w1_suffix: (local_experts, 2 * local_intermediate, hidden_size),
        w2_suffix: (local_experts, hidden_size, local_intermediate),
    }
    for (role, rank), shapes in realized.items():
        for suffix, expected_shape in expected_shapes.items():
            found = {fqn: shape for fqn, shape in shapes.items() if fqn.endswith(suffix)}
            assert found, (
                f"{role} rank {rank}: the final manifest holds no routed-expert `{suffix[1:]}` tensor"
            )
            wrong = sorted(fqn for fqn, shape in found.items() if shape != expected_shape)
            assert not wrong, (
                f"{role} rank {rank} did not realize MoE EP {case.moe_ep_size} x MoE TP "
                f"{moe_tp_size}: `{wrong[0]}` has shape {found[wrong[0]]}, expected {expected_shape}"
            )


def assert_cross_host_manifests(manifests: Mapping[ManifestKey, WeightManifest]) -> None:
    """Require one host for all donor manifests, and another host for all receiver manifests.

    Each manifest records the host that wrote it. A cross-node row transfers
    its weights between nodes only when the two MX roles ran on different hosts.
    """
    hosts: dict[str, set[str]] = {role: set() for role in MX_ROLES}
    for (_, role, rank), manifest in manifests.items():
        if role in hosts:
            assert "hostname" in manifest.context, (
                f"The {role} manifest of rank {rank} names no host"
            )
            hosts[role].add(str(manifest.context["hostname"]))
    for role, role_hosts in hosts.items():
        assert len(role_hosts) == 1, f"The {role} manifests name hosts {sorted(role_hosts)}"
    assert hosts["donor"] != hosts["receiver"], (
        f"The donor and the receiver both ran on {hosts['donor'].pop()}; a cross-node row "
        "needs two hosts"
    )


# --------------------------------------------------------------------------- #
# Artifacts and timing
# --------------------------------------------------------------------------- #


def report_timings(
    case: MxE2ECase,
    payloads: Mapping[str, Mapping[str, object]],
    manifests: Mapping[ManifestKey, WeightManifest],
    layout: MxRunLayout,
) -> list[dict[str, object]]:
    """Print one `MX E2E timing` line per role and rank and persist them as JSON.

    Meant to run from the test's cleanup path with whatever `payloads` and
    `manifests` exist (see `collect_available_payloads` and
    `collect_available_manifests`): a role or manifest that never appeared
    renders as `None`, so partial timing data survives a failed run.
    """
    rows: list[dict[str, object]] = []
    for role in ROLES:
        payload = payloads.get(role) or {}
        for rank in range(case.tp_size):
            final = manifests.get(("final", role, rank))
            transfer = manifests.get(("transfer", role, rank))
            row: dict[str, object] = {
                "role": role,
                "rank": rank,
                "load_seconds": payload.get("load_seconds"),
                "generate_seconds": payload.get("generate_seconds"),
                "manifest_final_seconds": final.context.get("build_seconds") if final else None,
                "manifest_transfer_seconds": (
                    transfer.context.get("build_seconds") if transfer else None
                ),
                "bytes_hashed": final.context.get("bytes_hashed") if final else None,
                "entry_count": len(final.entries) if final else None,
            }
            rows.append(row)
            print("MX E2E timing " + " ".join(f"{key}={value}" for key, value in row.items()))
    layout.timing_path.write_text(
        json.dumps({"tp_size": case.tp_size, "rows": rows}, indent=2) + "\n", encoding="utf-8"
    )
    return rows


def archive_run_artifacts(
    output_dir: str | Path | None, case_id: str, layout: MxRunLayout
) -> Path | None:
    """Copy payloads, logs, manifests, and timing into the CI-archived output directory.

    A case archived again into the same output directory, as when CI reruns a
    failed test, goes to `<case_id>.attempt-<n>`, so the earlier attempt's
    artifacts are kept.
    """
    if not output_dir:
        return None
    root = Path(output_dir) / "model_express"
    destination = root / case_id
    attempt = 1
    while destination.exists():
        attempt += 1
        destination = root / f"{case_id}.attempt-{attempt}"
    destination.mkdir(parents=True)
    for pattern in ("*.json", "*.log"):
        for path in layout.root.glob(pattern):
            if path.is_file():
                shutil.copy2(path, destination / path.name)
    if layout.manifest_dir.is_dir():
        manifest_destination = destination / layout.manifest_dir.name
        manifest_destination.mkdir(exist_ok=True)
        for path in layout.manifest_dir.glob("*.json"):
            shutil.copy2(path, manifest_destination / path.name)
    for role in ROLES:
        transfer_logs = layout.transfer_logs(role)
        if transfer_logs.is_dir():
            shutil.copytree(transfer_logs, destination / transfer_logs.name, dirs_exist_ok=True)
    print(f"MX E2E artifacts archived to {destination}")
    return destination


__all__ = [
    "DEFAULT_MX_METADATA_PORT",
    "FINAL_TIER_PAIRS",
    "IMAGE_PROBE_FILES",
    "MIN_PROBE_NEW_TOKENS",
    "MIN_PROBE_PROMPTS",
    "MINIMUM_MODELEXPRESS_VERSION",
    "MX_PREFLIGHT_SCRIPT",
    "MX_ROLES",
    "PEER_DIR_ENV",
    "PROBES",
    "ROLES",
    "SAFETENSORS_INDEX",
    "SELF_CHECK_FAILED_EXIT_CODE",
    "TRANSFER_TIER_KINDS",
    "WEIGHT_SUFFIXES",
    "WORKER_PATH",
    "DonorHandle",
    "ManifestKey",
    "MxE2ECase",
    "MxRunLayout",
    "PeerAgentInfo",
    "RemoteWorker",
    "archive_run_artifacts",
    "assert_cross_host_manifests",
    "assert_moe_partition",
    "assert_probe_payload",
    "assert_transfer_evidence",
    "assert_transfer_within_manifests",
    "assert_weight_manifests",
    "build_canonical_snapshot",
    "build_metadata_only_snapshot",
    "checkpoint_files",
    "collect_available_manifests",
    "collect_available_payloads",
    "collect_weight_manifests",
    "comparison_worker_args",
    "connect_peer_agent",
    "donor_session",
    "first_layers_checkpoint_files",
    "load_payload",
    "log_tail",
    "model_worker_args",
    "models_root",
    "moe_worker_args",
    "mx_metadata_ports",
    "mx_transfer_upper_bound",
    "probe_worker_args",
    "qualification_required",
    "remote_donor",
    "report_timings",
    "require_mx_environment",
    "resolve_model_path",
    "run_worker",
    "skip_or_fail",
    "stop_donor",
    "wait_for_donor",
    "worker_arguments",
    "worker_command",
    "worker_environment",
    "worker_environment_overrides",
]
