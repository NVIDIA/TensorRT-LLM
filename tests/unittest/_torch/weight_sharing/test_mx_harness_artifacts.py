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
"""Unit tests for the MX qualification harness (`mx_harness.py`) and its worker arguments.

Cleanup path: the qualification test writes its timing report and archives
its artifacts from a `finally` block, so those helpers must cope with whatever
a failed run leaves behind: absent or truncated payloads, manifest files that
are not JSON or not manifests at all, and roles that never started. These
tests lay out exactly that and check that `timing.json` still lands in the
archive without raising, which would otherwise replace the failure that ended
the run.

Transfer bound: `mx_transfer_upper_bound` counts parameters that view a
shared storage at the same offset once, at the largest of their sizes, and
`assert_transfer_within_manifests` rejects a receiver rank whose RDMA record
moves more than its manifest holds.

Probe arguments: the probe tests check how a row's probe becomes
`mx_e2e_worker.py` arguments, including missing probe images, and that the
worker rejects inconsistent probe arguments and sizes every role of an
image-probe row alike. A row's long prompt adds one token-ID prompt, and the
engine limits of every role fit it.

Donor snapshot: a row that loads only the first decoder layers of a sharded
checkpoint links only the shards those layers need, and its snapshot is named
by the identity of exactly the linked files. A checkpoint with a numbered layer
stack outside `model.layers.` is rejected instead of losing that stack's shards.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.weight_sharing import (
    ArtifactIdentity,
    build_weight_manifest,
    manifest_file_name,
    write_weight_manifest,
)

__extra_import_path__ = ["~/tests/integration"]
from defs.model_express import mx_e2e_worker  # noqa: E402
from defs.model_express.mx_harness import (  # noqa: E402
    IMAGE_PROBE_FILES,
    MX_ROLES,
    ROLES,
    SAFETENSORS_INDEX,
    MxE2ECase,
    MxRunLayout,
    archive_run_artifacts,
    assert_transfer_within_manifests,
    assert_weight_manifests,
    build_canonical_snapshot,
    collect_available_manifests,
    collect_available_payloads,
    collect_weight_manifests,
    first_layers_checkpoint_files,
    mx_transfer_upper_bound,
    probe_worker_args,
    report_timings,
)

pytestmark = pytest.mark.cpu_only


class _TwoTensorModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.arange(8, dtype=torch.float32).reshape(2, 4))
        self.register_buffer("scale", torch.tensor([0.5, 0.25]))


def _case() -> MxE2ECase:
    return MxE2ECase(
        model_env="TRTLLM_MX_UNIT_MODEL",
        default_model_subdir="tiny",
        repository_cache_prefix="models--trtllm-mx-unit--tp1",
        tp_size=1,
    )


def _failed_run(root: Path) -> MxRunLayout:
    """Lay out what a run that died in the receiver leaves behind."""
    layout = MxRunLayout(root)
    layout.manifest_dir.mkdir(parents=True)
    layout.transfer_logs("receiver").mkdir()
    (layout.transfer_logs("receiver") / "rank0.log").write_text("partial\n", encoding="utf-8")
    # The baseline finished, the donor's payload was cut off mid-write, and the
    # receiver died before writing one.
    layout.output("baseline").write_text(
        json.dumps({"role": "baseline", "load_seconds": 1.5, "generate_seconds": 0.25}),
        encoding="utf-8",
    )
    layout.output("donor").write_text('{"role": "donor", "load_seconds": ', encoding="utf-8")
    layout.log("receiver").write_text("MX E2E worker exited with status 1\n", encoding="utf-8")
    # One complete manifest, one object without manifest keys, one that is
    # valid JSON but not an object, and one file that is not a manifest at all.
    write_weight_manifest(
        build_weight_manifest(_TwoTensorModule()),
        layout.manifest_dir / manifest_file_name("final", "baseline", 0),
    )
    (layout.manifest_dir / manifest_file_name("final", "donor", 0)).write_text(
        "{}\n", encoding="utf-8"
    )
    (layout.manifest_dir / manifest_file_name("transfer", "donor", 0)).write_text(
        "[]\n", encoding="utf-8"
    )
    (layout.manifest_dir / "notes.txt").write_text("not a manifest\n", encoding="utf-8")
    return layout


def test_collectors_tolerate_partial_and_malformed_run_state(tmp_path: Path) -> None:
    layout = _failed_run(tmp_path / "run")

    payloads = collect_available_payloads(layout)
    manifests = collect_available_manifests(layout.manifest_dir)

    assert set(payloads) == {"baseline"}
    assert payloads["baseline"]["load_seconds"] == 1.5
    assert set(manifests) == {("final", "baseline", 0)}
    assert len(manifests[("final", "baseline", 0)].entries) == 2


def test_timing_report_and_archive_survive_a_failed_run(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    layout = _failed_run(tmp_path / "run")

    rows = report_timings(
        _case(),
        collect_available_payloads(layout),
        collect_available_manifests(layout.manifest_dir),
        layout,
    )
    destination = archive_run_artifacts(tmp_path / "output", "llama-bf16-tp1", layout)

    assert [row["role"] for row in rows] == list(ROLES)
    by_role = {row["role"]: row for row in rows}
    assert by_role["baseline"]["load_seconds"] == 1.5
    assert by_role["baseline"]["entry_count"] == 2
    assert by_role["baseline"]["manifest_final_seconds"] is not None
    assert by_role["donor"]["load_seconds"] is None
    assert by_role["donor"]["manifest_transfer_seconds"] is None
    assert by_role["receiver"]["generate_seconds"] is None
    assert json.loads(layout.timing_path.read_text(encoding="utf-8")) == {
        "tp_size": 1,
        "rows": rows,
    }
    # capfd, not capsys: tests/unittest/conftest.py has an autouse fixture
    # (cuda_error_early_quit) that takes capfd, and pytest forbids holding
    # capsys and capfd in the same test.
    assert capfd.readouterr().out.count("MX E2E timing role=") == len(ROLES)

    assert destination == tmp_path / "output" / "model_express" / "llama-bf16-tp1"
    assert (destination / "timing.json").read_text(
        encoding="utf-8"
    ) == layout.timing_path.read_text(encoding="utf-8")
    # Payloads and logs are archived as they are, including the truncated one.
    assert (destination / "baseline.json").is_file()
    assert (destination / "donor.json").is_file()
    assert (destination / "receiver.log").is_file()
    archived_manifests = sorted(path.name for path in (destination / "weight-manifests").iterdir())
    assert archived_manifests == sorted(path.name for path in layout.manifest_dir.glob("*.json"))
    assert (destination / "receiver-transfer-logs" / "rank0.log").is_file()


def test_archive_keeps_earlier_attempts_of_the_same_case(tmp_path: Path) -> None:
    layout = _failed_run(tmp_path / "run")
    root = tmp_path / "output" / "model_express"

    first = archive_run_artifacts(tmp_path / "output", "llama-bf16-tp1", layout)
    layout.log("receiver").write_text("second attempt\n", encoding="utf-8")
    second = archive_run_artifacts(tmp_path / "output", "llama-bf16-tp1", layout)
    third = archive_run_artifacts(tmp_path / "output", "llama-bf16-tp1", layout)

    assert (first, second, third) == (
        root / "llama-bf16-tp1",
        root / "llama-bf16-tp1.attempt-2",
        root / "llama-bf16-tp1.attempt-3",
    )
    assert (first / "receiver.log").read_text(encoding="utf-8") == (
        "MX E2E worker exited with status 1\n"
    )
    assert (second / "receiver.log").read_text(encoding="utf-8") == "second attempt\n"


def test_archive_is_skipped_without_an_output_dir(tmp_path: Path) -> None:
    layout = _failed_run(tmp_path / "run")

    assert archive_run_artifacts(None, "llama-bf16-tp1", layout) is None
    assert archive_run_artifacts("", "llama-bf16-tp1", layout) is None
    assert not (tmp_path / "model_express").exists()


def _write_mx_manifests(manifest_dir: Path, *, donor_preloaded: bool = False) -> None:
    """Write the final and transfer manifests of a TP=1 MX donor/receiver run without a baseline."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    module = _TwoTensorModule()
    contexts = {
        ("final", "donor"): {
            "checkpoint_format": "MX",
            "weights_preloaded": donor_preloaded,
            "world_size": 1,
        },
        ("final", "receiver"): {
            "checkpoint_format": "MX",
            "weights_preloaded": True,
            "world_size": 1,
        },
        ("transfer", "donor"): {"boundary": "donor_publish"},
        ("transfer", "receiver"): {"boundary": "receiver_p2p_success"},
    }
    for (family, role), extra in contexts.items():
        context = {"family": family, "role": role, "rank": 0, **extra}
        write_weight_manifest(
            build_weight_manifest(module, context=context),
            manifest_dir / manifest_file_name(family, role, 0),
        )


def test_mx_role_manifests_pass_without_a_baseline(tmp_path: Path) -> None:
    _write_mx_manifests(tmp_path)

    manifests = collect_weight_manifests(tmp_path, _case(), roles=MX_ROLES)
    assert sorted(manifests) == [
        ("final", "donor", 0),
        ("final", "receiver", 0),
        ("transfer", "donor", 0),
        ("transfer", "receiver", 0),
    ]
    assert_weight_manifests(_case(), manifests, roles=MX_ROLES)

    # The default roles still require the HF baseline's final manifest.
    with pytest.raises(pytest.fail.Exception, match=r"absent=\[\('final', 'baseline', 0\)\]"):
        collect_weight_manifests(tmp_path, _case())


def test_mx_role_manifests_still_reject_a_preloaded_donor(tmp_path: Path) -> None:
    # A donor that itself received weights from another live MX source.
    _write_mx_manifests(tmp_path, donor_preloaded=True)
    manifests = collect_weight_manifests(tmp_path, _case(), roles=MX_ROLES)

    with pytest.raises(AssertionError, match="donor must load from disk"):
        assert_weight_manifests(_case(), manifests, roles=MX_ROLES)


class _ExtraBufferModule(_TwoTensorModule):
    """`_TwoTensorModule` with one more buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("extra", torch.ones(2))


def _changed(name: str, delta: float = 1.0) -> nn.Module:
    """A `_TwoTensorModule` whose first element of `name` is raised by `delta`."""
    module = _TwoTensorModule()
    with torch.no_grad():
        getattr(module, name).view(-1)[0] += delta
    return module


def _write_role_manifests(manifest_dir: Path, final_modules: dict[str, nn.Module]) -> None:
    """Write a TP=1 run whose roles' final manifests come from `final_modules`.

    Roles not in `final_modules` use `_TwoTensorModule`, and both transfer
    manifests do, so the transfer tier passes and the final tier decides.
    """
    _write_mx_manifests(manifest_dir)
    contexts = {
        "baseline": {"checkpoint_format": "HF", "weights_preloaded": False},
        "donor": {"checkpoint_format": "MX", "weights_preloaded": False},
        "receiver": {"checkpoint_format": "MX", "weights_preloaded": True},
    }
    for role, extra in contexts.items():
        path = manifest_dir / manifest_file_name("final", role, 0)
        path.unlink(missing_ok=True)
        context = {"family": "final", "role": role, "rank": 0, "world_size": 1, **extra}
        write_weight_manifest(
            build_weight_manifest(final_modules.get(role, _TwoTensorModule()), context=context),
            path,
        )


_PARAM_CAVEAT = (
    " (receiver parameters are the donor's transferred bytes, so a bad donor load reads the same)"
)


@pytest.mark.parametrize(
    ("final_modules", "expected_note"),
    [
        (
            {"baseline": _changed("weight")},
            "  weight: baseline differs from donor and receiver" + _PARAM_CAVEAT,
        ),
        ({"baseline": _changed("scale")}, "  scale: baseline differs from donor and receiver"),
        ({"donor": _changed("scale")}, "  scale: donor differs from baseline and receiver"),
        ({"receiver": _changed("scale")}, "  scale: receiver differs from baseline and donor"),
        (
            {"baseline": _changed("weight", 1.0), "donor": _changed("weight", 2.0)},
            "  weight: no two roles agree",
        ),
        (
            {"baseline": _ExtraBufferModule()},
            "  extra: baseline differs from donor and receiver",
        ),
    ],
    ids=[
        "baseline-param",
        "baseline-buffer",
        "donor",
        "receiver",
        "no-two-agree",
        "missing-tensor",
    ],
)
def test_final_tier_failure_names_the_role_that_disagrees(
    tmp_path: Path, final_modules: dict[str, nn.Module], expected_note: str
) -> None:
    _write_role_manifests(tmp_path, final_modules)
    manifests = collect_weight_manifests(tmp_path, _case())

    with pytest.raises(pytest.fail.Exception) as failure:
        assert_weight_manifests(_case(), manifests)

    message = str(failure.value)
    reports, note = message.split("\n roles that disagree with the others on rank 0:\n")
    assert note == expected_note
    # Every differing pair is reported, not only the first one.
    differing_pairs = {
        line.split(": ", 1)[1]
        for line in reports.splitlines()
        if line.startswith("Weight manifests differ: ")
    }
    assert len(differing_pairs) == (3 if "no two roles agree" in expected_note else 2)


def test_final_tier_failure_locates_a_changed_parameter_byte(tmp_path: Path) -> None:
    baseline = _TwoTensorModule()
    with torch.no_grad():
        # Element 6 is 7.0 (0x40E00000) in the baseline and 6.0 (0x40C00000) elsewhere:
        # its byte 2, byte 26 of the tensor, reads 0xE0 against 0xC0.
        baseline.weight[1, 2] = 7.0
    _write_role_manifests(tmp_path, {"baseline": baseline})
    manifests = collect_weight_manifests(tmp_path, _case())

    with pytest.raises(pytest.fail.Exception) as failure:
        assert_weight_manifests(_case(), manifests)

    assert (
        "1 of 1 1 MiB chunks differ (bytes 0-32); consistent with a single change of -32 at byte 26"
    ) in str(failure.value)


class _ScalarBuffersModule(nn.Module):
    """`count` one-element buffers, `b00`, `b01`, ..., that all hold `value`."""

    def __init__(self, count: int, value: float) -> None:
        super().__init__()
        for index in range(count):
            self.register_buffer(f"b{index:02d}", torch.full((1,), value))


def test_final_tier_note_lists_at_most_twenty_tensors(tmp_path: Path) -> None:
    _write_role_manifests(
        tmp_path,
        {
            "baseline": _ScalarBuffersModule(22, 1.0),
            "donor": _ScalarBuffersModule(22, 0.0),
            "receiver": _ScalarBuffersModule(22, 0.0),
        },
    )
    manifests = collect_weight_manifests(tmp_path, _case())

    with pytest.raises(pytest.fail.Exception) as failure:
        assert_weight_manifests(_case(), manifests)

    note = str(failure.value).split("\n roles that disagree with the others on rank 0:\n")[1]
    assert note.splitlines() == [
        *(f"  b{index:02d}: baseline differs from donor and receiver" for index in range(20)),
        "  ... and 2 more",
    ]


def test_exempt_tensors_neither_fail_the_final_tier_nor_appear_in_the_note(
    tmp_path: Path,
) -> None:
    _write_role_manifests(tmp_path, {"baseline": _changed("weight")})
    manifests = collect_weight_manifests(tmp_path, _case())
    case = dataclasses.replace(_case(), final_manifest_exempt_patterns=("weight",))

    assert_weight_manifests(case, manifests)


def test_manifest_roles_must_include_both_mx_roles(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="include"):
        collect_weight_manifests(tmp_path, _case(), roles=("baseline", "donor"))
    with pytest.raises(ValueError, match="include"):
        assert_weight_manifests(_case(), {}, roles=("donor", "donor", "receiver"))


class _SharedStorageModule(nn.Module):
    """A tied head, a runtime alias module, two empty parameters, and a buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(4, 2)
        self.norm = nn.LayerNorm(2)
        self.next_layer_layernorm = self.norm
        self.lm_head = nn.Linear(2, 4, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self.empty = nn.Parameter(torch.empty(0))
        self.other_empty = nn.Parameter(torch.empty(0))
        self.register_buffer("scale", torch.ones(2))


def test_mx_transfer_upper_bound_counts_each_shared_view_once() -> None:
    # The MX catalog holds embed_tokens.weight (which the head shares),
    # norm.weight, norm.bias, and one empty parameter: 32 + 8 + 8 + 0 bytes.
    # The bound counts the second empty parameter as well.
    assert mx_transfer_upper_bound(build_weight_manifest(_SharedStorageModule())) == (5, 48)


class _SharedStartModule(nn.Module):
    """Two parameters that start at the same element of one storage, the larger registered first."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.arange(8, dtype=torch.float32))
        self.a_prefix = nn.Parameter(self.weight.data[:2])


def test_mx_transfer_upper_bound_counts_a_shared_start_at_its_largest_view() -> None:
    # ModelExpress registers `weight` (32 bytes), the first in module order, at
    # the shared data pointer, while the manifest lists `a_prefix` (8 bytes)
    # first because its entries are sorted by name.
    assert mx_transfer_upper_bound(build_weight_manifest(_SharedStartModule())) == (1, 32)


@pytest.mark.parametrize(
    "logged, within",
    [
        pytest.param("4 tensors, 0.00 GB", True, id="empty-parameters-merged"),
        pytest.param("5 tensors, 0.00 GB", True, id="bound"),
        pytest.param("6 tensors, 0.00 GB", False, id="shared-storage-sent-twice"),
        pytest.param("5 tensors, 0.02 GB", False, id="too-many-bytes"),
    ],
)
def test_receiver_transfer_must_stay_within_its_manifest(
    tmp_path: Path, logged: str, within: bool
) -> None:
    manifests = {("transfer", "receiver", 0): build_weight_manifest(_SharedStorageModule())}
    receiver_log = tmp_path / "receiver.log"
    receiver_log.write_text(f"[Worker 0] INFO: [TIMING] RDMA transfer complete: {logged}, 1.0s\n")

    if within:
        assert_transfer_within_manifests(_case(), receiver_log, manifests)
    else:
        with pytest.raises(pytest.fail.Exception, match="moved more than"):
            assert_transfer_within_manifests(_case(), receiver_log, manifests)


class _TiedLmHeadModule(nn.Module):
    """Minimal model matching the `model.embed_tokens.weight` / `lm_head.weight` FQN contract."""

    def __init__(self, *, mode: str) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(4, 4, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        if mode == "tied":
            self.lm_head.weight = self.model.embed_tokens.weight
        elif mode == "untied":
            pass
        elif mode == "disjoint-offset":
            backing = torch.zeros(32, dtype=torch.bfloat16)
            self.model.embed_tokens.weight = nn.Parameter(backing[:16].view(4, 4))
            self.lm_head.weight = nn.Parameter(backing[16:].view(4, 4))
        elif mode == "transposed-view":
            backing = torch.zeros(16, dtype=torch.bfloat16)
            self.model.embed_tokens.weight = nn.Parameter(backing.view(4, 4))
            self.lm_head.weight = nn.Parameter(backing.view(4, 4).t())
        else:
            raise ValueError(f"Unknown mode: {mode}")


@pytest.mark.parametrize(
    "model_env, rank_modes, should_pass",
    [
        pytest.param(
            "TRTLLM_MX_QWEN3_TIED_MODEL", ("tied", "tied"), True, id="tied-row-all-ranks-tied"
        ),
        pytest.param(
            "TRTLLM_MX_QWEN3_TIED_MODEL", ("untied", "untied"), False, id="tied-row-untied-input"
        ),
        pytest.param(
            "TRTLLM_MX_QWEN3_TIED_MODEL", ("tied", "untied"), False, id="tied-row-rank1-untied"
        ),
        pytest.param(
            "TRTLLM_MX_QWEN3_TIED_MODEL",
            ("disjoint-offset", "disjoint-offset"),
            False,
            id="tied-row-disjoint-offset",
        ),
        pytest.param(
            "TRTLLM_MX_QWEN3_TIED_MODEL",
            ("transposed-view", "transposed-view"),
            False,
            id="tied-row-transposed-view",
        ),
        pytest.param(
            "TRTLLM_MX_QWEN3_MODEL", ("untied", "untied"), True, id="untied-row-untied-input"
        ),
    ],
)
def test_tied_row_requires_aliased_lm_head_and_embedding(
    tmp_path: Path, model_env: str, rank_modes: tuple[str, str], should_pass: bool
) -> None:
    case = MxE2ECase(
        model_env=model_env,
        default_model_subdir="tiny",
        repository_cache_prefix="models--trtllm-mx-unit--tp2",
        tp_size=len(rank_modes),
    )
    manifests = {
        ("transfer", "receiver", rank): build_weight_manifest(_TiedLmHeadModule(mode=mode))
        for rank, mode in enumerate(rank_modes)
    }
    receiver_log = tmp_path / "receiver.log"
    receiver_log.write_text(
        "".join(
            f"[Worker {rank}] INFO: [TIMING] RDMA transfer complete: "
            f"{mx_transfer_upper_bound(manifests[('transfer', 'receiver', rank)])[0]} "
            "tensors, 0.00 GB, 1.0s\n"
            for rank in range(len(rank_modes))
        )
    )

    if should_pass:
        assert_transfer_within_manifests(case, receiver_log, manifests)
    else:
        with pytest.raises(pytest.fail.Exception, match="tied LM head"):
            assert_transfer_within_manifests(case, receiver_log, manifests)


def _image_probe_case() -> MxE2ECase:
    """Return a unit-test row that requests the image probe."""
    return MxE2ECase(
        model_env="TRTLLM_MX_UNIT_MODEL",
        default_model_subdir="tiny",
        repository_cache_prefix="models--trtllm-mx-unit--tp1",
        tp_size=1,
        probe="image",
    )


def test_image_probe_case_builds_worker_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An image-probe row passes the shared test images to every role; a text row passes nothing."""
    test_data = tmp_path / "multimodals" / "test_data"
    test_data.mkdir(parents=True)
    for file_name in IMAGE_PROBE_FILES:
        (test_data / file_name).write_bytes(b"")
    monkeypatch.setenv("LLM_MODELS_ROOT", str(tmp_path))

    assert probe_worker_args(_case()) == ()
    assert probe_worker_args(_image_probe_case()) == (
        "--probe",
        "image",
        "--image",
        str(test_data / "seashore.png"),
        "--image",
        str(test_data / "inpaint.png"),
    )


@pytest.mark.parametrize("required", [False, True], ids=["optional", "required"])
def test_image_probe_without_test_images_skips_or_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, required: bool
) -> None:
    """Missing probe images skip the row, or fail it when qualification is required."""
    monkeypatch.setenv("LLM_MODELS_ROOT", str(tmp_path))
    if required:
        monkeypatch.setenv("TRTLLM_MX_E2E_REQUIRED", "1")
    else:
        monkeypatch.delenv("TRTLLM_MX_E2E_REQUIRED", raising=False)

    expected = pytest.fail.Exception if required else pytest.skip.Exception
    with pytest.raises(expected, match="probe image does not exist"):
        probe_worker_args(_image_probe_case())


def test_long_prompt_case_builds_worker_args() -> None:
    """A text row with a long prompt passes its length to every role."""
    case = dataclasses.replace(_case(), long_prompt_tokens=129)

    assert probe_worker_args(case) == ("--long-prompt-tokens", "129")


def test_mx_e2e_case_rejects_a_long_prompt_without_the_text_probe() -> None:
    with pytest.raises(ValueError, match="long prompt needs the text probe"):
        dataclasses.replace(_image_probe_case(), long_prompt_tokens=129)


# The second length exceeds the worker's default token budget, so only a budget that grows
# with the long prompt admits it.
@pytest.mark.parametrize("long_tokens", [129, mx_e2e_worker._MAX_NUM_TOKENS + 1])
def test_worker_long_prompt_extends_the_text_probe_and_its_limits(long_tokens: int) -> None:
    """The long prompt joins the fixed prompts, and every role sizes its engine for it alike."""
    kwargs = {}
    for role, role_args in (
        ("baseline", []),
        ("donor", ["--mx-url", "http://mx"]),
        ("receiver", ["--mx-url", "http://mx"]),
    ):
        args = mx_e2e_worker._parse_args(
            ["--role", role, "--model", "m", "--tp-size", "1", "--output", "o.json"]
            + role_args
            + ["--long-prompt-tokens", str(long_tokens)]
        )
        kwargs[role] = mx_e2e_worker._llm_kwargs(args)
        prompts = mx_e2e_worker._probe_prompts(None, args)
        assert prompts[:-1] == [list(prompt) for prompt in mx_e2e_worker._PROMPT_TOKEN_IDS]
        assert len(prompts[-1]) == long_tokens
        assert all(0 < token_id < 30000 for token_id in prompts[-1])

    for role_kwargs in kwargs.values():
        assert role_kwargs["max_batch_size"] == len(mx_e2e_worker._PROMPT_TOKEN_IDS) + 1
        assert role_kwargs["max_seq_len"] >= long_tokens + mx_e2e_worker._MAX_NEW_TOKENS
        assert role_kwargs["max_num_tokens"] >= long_tokens
        for key in ("max_batch_size", "max_num_tokens", "max_seq_len"):
            assert role_kwargs[key] == kwargs["baseline"][key]


def test_mx_e2e_case_rejects_unknown_probe() -> None:
    """A row cannot request a probe that the worker does not implement."""
    with pytest.raises(ValueError, match="Unknown MX E2E probe"):
        MxE2ECase(
            model_env="TRTLLM_MX_UNIT_MODEL",
            default_model_subdir="tiny",
            repository_cache_prefix="models--trtllm-mx-unit--tp1",
            tp_size=1,
            probe="video",
        )


_WORKER_ARGS = ["--role", "baseline", "--model", "m", "--tp-size", "1", "--output", "o.json"]


@pytest.mark.parametrize(
    "extra_args",
    [
        pytest.param(["--probe", "image"], id="image-probe-without-images"),
        pytest.param(["--image", "a.png"], id="images-without-image-probe"),
        pytest.param(
            [
                "--probe",
                "image",
                "--image",
                "a.png",
                "--eval-task",
                "GSM8K",
                "--eval-num-samples",
                "1",
                "--eval-dataset-path",
                "d",
                "--eval-max-input-len",
                "1",
                "--eval-max-output-len",
                "1",
            ],
            id="image-probe-with-eval",
        ),
        pytest.param(
            ["--probe", "image", "--image", "a.png", "--long-prompt-tokens", "129"],
            id="long-prompt-with-image-probe",
        ),
        pytest.param(["--long-prompt-tokens", "12"], id="long-prompt-not-longer"),
        pytest.param(
            [
                "--long-prompt-tokens",
                "129",
                "--eval-task",
                "GSM8K",
                "--eval-num-samples",
                "1",
                "--eval-dataset-path",
                "d",
                "--eval-max-input-len",
                "1",
                "--eval-max-output-len",
                "1",
            ],
            id="long-prompt-with-eval",
        ),
    ],
)
def test_worker_rejects_inconsistent_probe_args(extra_args: list[str]) -> None:
    """The worker refuses probe arguments that would not produce the requested probe."""
    with pytest.raises(SystemExit):
        mx_e2e_worker._parse_args(_WORKER_ARGS + extra_args)


def test_worker_image_probe_sizes_every_role_alike() -> None:
    """Image-probe engine limits do not depend on the role, so `SourceIdentity` can match."""
    image_args = ["--probe", "image", "--image", "a.png", "--image", "b.png"]
    kwargs = {}
    for role, role_args in (
        ("baseline", []),
        ("donor", ["--mx-url", "http://mx"]),
        ("receiver", ["--mx-url", "http://mx"]),
    ):
        args = mx_e2e_worker._parse_args(
            ["--role", role, "--model", "m", "--tp-size", "1", "--output", "o.json"]
            + role_args
            + image_args
        )
        assert args.image == [Path("a.png"), Path("b.png")]
        kwargs[role] = mx_e2e_worker._llm_kwargs(args)

    for role_kwargs in kwargs.values():
        assert role_kwargs["skip_tokenizer_init"] is False
        assert role_kwargs["max_batch_size"] == 2 * len(mx_e2e_worker._IMAGE_PROBE_QUESTIONS)
        for key in ("max_batch_size", "max_num_tokens", "max_seq_len"):
            assert role_kwargs[key] == kwargs["baseline"][key]


@pytest.mark.parametrize("exact_comparison", [False, True], ids=["batched", "exact"])
def test_worker_preserves_probe_request_shapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exact_comparison: bool
) -> None:
    """Exercise the worker entry point with batch-sensitive model output."""
    output = tmp_path / "probe.json"
    monkeypatch.setattr(mx_e2e_worker, "_PROMPT_TOKEN_IDS", ((11, 12), (21, 22, 23)))
    monkeypatch.setattr(mx_e2e_worker, "_MAX_NEW_TOKENS", 3)
    command = [
        "mx_e2e_worker.py",
        "--role",
        "baseline",
        "--model",
        "unit-model",
        "--tp-size",
        "1",
        "--output",
        str(output),
    ]
    if exact_comparison:
        command.append("--exact-token-comparison")
    monkeypatch.setattr(sys, "argv", command)

    def generate_batch(
        batch: list[list[int]], sampling_params: mx_e2e_worker.SamplingParams
    ) -> list[SimpleNamespace]:
        output_length = sampling_params.max_tokens
        assert output_length is not None
        token_offset = 100 if len(batch) > 1 else 0
        return [
            SimpleNamespace(
                prompt_token_ids=prompt,
                outputs=[SimpleNamespace(token_ids=[prompt[0] + token_offset] * output_length)],
            )
            for prompt in batch
        ]

    with patch.object(mx_e2e_worker, "LLM", autospec=True) as model_class:
        model = model_class.return_value
        model.__enter__.return_value = model
        model.generate.side_effect = generate_batch
        mx_e2e_worker.main()

    payload = json.loads(output.read_text(encoding="utf-8"))
    expected_offset = 0 if exact_comparison else 100
    assert payload["prompt_count"] == 2
    assert payload["prompt_lengths"] == [2, 3]
    assert payload["token_ids"] == [[11 + expected_offset] * 3, [21 + expected_offset] * 3]


# A three-layer checkpoint in four shards: layer 0 shares a shard with the
# embedding, layer 1 has its own shard, layer 2 shares one with the final norm
# and LM head, and the MTP layer 3 has its own.
_SHARDED_WEIGHT_MAP = {
    "model.embed_tokens.weight": "model-00001-of-00004.safetensors",
    "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00004.safetensors",
    "model.layers.1.self_attn.o_proj.weight": "model-00002-of-00004.safetensors",
    "model.layers.1.mlp.gate.weight": "model-00002-of-00004.safetensors",
    "model.layers.2.self_attn.o_proj.weight": "model-00003-of-00004.safetensors",
    "model.norm.weight": "model-00003-of-00004.safetensors",
    "lm_head.weight": "model-00003-of-00004.safetensors",
    "model.layers.3.eh_proj.weight": "model-00004-of-00004.safetensors",
}


# The same layout in DeepSeek's own tensor names. The decoder layers sit at the
# root as `layers.N.`, and the MTP layer under `mtp.0.` has its own shard.
_DEEPSEEK_SHARDED_WEIGHT_MAP = {
    "embed.weight": "model-00001-of-00004.safetensors",
    "layers.0.attn.wq_a.weight": "model-00001-of-00004.safetensors",
    "layers.1.attn.wq_a.weight": "model-00002-of-00004.safetensors",
    "layers.1.ffn.gate.weight": "model-00002-of-00004.safetensors",
    "layers.2.attn.wq_a.weight": "model-00003-of-00004.safetensors",
    "norm.weight": "model-00003-of-00004.safetensors",
    "head.weight": "model-00003-of-00004.safetensors",
    "mtp.0.attn.wq_a.weight": "model-00004-of-00004.safetensors",
}


# The same layout in a composite vision-language checkpoint, such as a Qwen4Exp one. The
# text model sits under `model.language_model.`, the vision tower under `model.visual.`, and
# the MTP tensors under `mtp.` have their own shard.
_COMPOSITE_SHARDED_WEIGHT_MAP = {
    "model.language_model.embed_tokens.weight": "model-00001-of-00004.safetensors",
    "model.visual.blocks.0.attn.qkv.weight": "model-00001-of-00004.safetensors",
    "model.language_model.layers.0.mlp.gate.weight": "model-00001-of-00004.safetensors",
    "model.language_model.layers.1.mlp.gate.weight": "model-00002-of-00004.safetensors",
    "model.language_model.layers.2.mlp.gate.weight": "model-00003-of-00004.safetensors",
    "lm_head.weight": "model-00003-of-00004.safetensors",
    "mtp.layers.0.mlp.gate.weight": "model-00004-of-00004.safetensors",
    "mtp.fc_embedding.weight": "model-00004-of-00004.safetensors",
}


def _sharded_checkpoint(root: Path, weight_map: dict[str, str] = _SHARDED_WEIGHT_MAP) -> Path:
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"num_hidden_layers": 3}), encoding="utf-8")
    (root / SAFETENSORS_INDEX).write_text(
        json.dumps({"metadata": {"total_size": 8}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    for shard in sorted(set(weight_map.values())):
        (root / shard).write_bytes(shard.encode())
    return root


def _snapshot_files(snapshot: Path) -> set[str]:
    return {path.relative_to(snapshot).as_posix() for path in snapshot.rglob("*")}


def test_first_layers_keep_only_the_shards_those_layers_need(tmp_path: Path) -> None:
    model_path = _sharded_checkpoint(tmp_path / "model")
    files = tuple(sorted(model_path.iterdir()))

    kept_files, index = first_layers_checkpoint_files(model_path, files, num_hidden_layers=1)

    # Layer 0 and the embedding share shard 1; shard 3 holds the norm and LM
    # head beside layer 2, which the load ignores.
    assert {path.name for path in kept_files} == {
        "config.json",
        "model-00001-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
    }
    restricted = json.loads(index)
    assert restricted["metadata"] == {"total_size": 8}
    assert restricted["weight_map"] == {
        name: shard
        for name, shard in _SHARDED_WEIGHT_MAP.items()
        if shard in ("model-00001-of-00004.safetensors", "model-00003-of-00004.safetensors")
    }


@pytest.mark.parametrize(
    "weight_map",
    [
        pytest.param(_DEEPSEEK_SHARDED_WEIGHT_MAP, id="deepseek"),
        pytest.param(_COMPOSITE_SHARDED_WEIGHT_MAP, id="composite-vision-language"),
    ],
)
def test_first_layers_read_other_layouts_and_leave_out_their_mtp_layers(
    tmp_path: Path, weight_map: dict[str, str]
) -> None:
    model_path = _sharded_checkpoint(tmp_path / "model", weight_map)

    kept_files, index = first_layers_checkpoint_files(
        model_path, tuple(sorted(model_path.iterdir())), num_hidden_layers=1
    )

    # Layer 0 and the embedding share shard 1, and shard 3 holds the LM head. A
    # target-only load builds no MTP layer, so shard 4 is left out.
    assert {path.name for path in kept_files} == {
        "config.json",
        "model-00001-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
    }
    assert set(json.loads(index)["weight_map"]) == {
        name
        for name, shard in weight_map.items()
        if shard in ("model-00001-of-00004.safetensors", "model-00003-of-00004.safetensors")
    }


def test_first_layers_reject_a_layer_stack_outside_the_decoder(tmp_path: Path) -> None:
    model_path = _sharded_checkpoint(tmp_path / "model")
    index_path = model_path / SAFETENSORS_INDEX
    index = json.loads(index_path.read_text(encoding="utf-8"))
    # A vision encoder layer that the load needs, in shard 2 beside decoder
    # layer 1; a one-layer selection by layer number would leave shard 2 out.
    index["weight_map"]["vision_tower.encoder.layers.20.mlp.fc1.weight"] = (
        "model-00002-of-00004.safetensors"
    )
    index_path.write_text(json.dumps(index), encoding="utf-8")

    with pytest.raises(ValueError, match=r"'vision_tower\.encoder\.layers\.20\.mlp\.fc1\.weight'"):
        first_layers_checkpoint_files(
            model_path, tuple(sorted(model_path.iterdir())), num_hidden_layers=1
        )


@pytest.mark.parametrize(
    "model_kwargs",
    [
        pytest.param({"num_hidden_layers": 2}, id="top-level"),
        pytest.param(
            {"text_config": {"num_hidden_layers": 2, "layer_types": ["linear_attention"] * 2}},
            id="text-config",
        ),
    ],
)
def test_snapshot_of_the_first_layers_holds_and_hashes_only_their_shards(
    tmp_path: Path, model_kwargs: dict[str, object]
) -> None:
    """A vision-language row sets the layer count under `text_config`."""
    model_path = _sharded_checkpoint(tmp_path / "model")
    case = MxE2ECase(
        model_env="TRTLLM_MX_UNIT_MODEL",
        default_model_subdir="tiny",
        repository_cache_prefix="models--trtllm-mx-unit--first-layers-tp1",
        tp_size=1,
        model_kwargs=model_kwargs,
    )

    snapshot = build_canonical_snapshot(case, model_path, tmp_path / "run")

    assert _snapshot_files(snapshot) == {
        "config.json",
        SAFETENSORS_INDEX,
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
    }
    assert set(json.loads((snapshot / SAFETENSORS_INDEX).read_text())["weight_map"]) == {
        name for name in _SHARDED_WEIGHT_MAP if not name.startswith("model.layers.3.")
    }
    # The snapshot is named by the identity of exactly its files.
    expected_identity = ArtifactIdentity.from_checkpoint(_copy_of(snapshot, tmp_path / "copy"))
    assert snapshot.name == expected_identity.digest
    assert not list((tmp_path / "run" / "donor-hf-cache").glob("staging-*"))


def test_snapshot_of_a_full_row_links_every_checkpoint_file(tmp_path: Path) -> None:
    model_path = _sharded_checkpoint(tmp_path / "model")

    snapshot = build_canonical_snapshot(_case(), model_path, tmp_path / "run")

    assert _snapshot_files(snapshot) == {path.name for path in model_path.iterdir()}
    assert all((snapshot / path.name).is_symlink() for path in model_path.iterdir())
    assert snapshot.name == ArtifactIdentity.from_checkpoint(model_path).digest


def test_snapshot_of_a_full_row_keeps_a_hub_revision_identity(tmp_path: Path) -> None:
    revision = "0123456789abcdef0123456789abcdef01234567"
    snapshots = tmp_path / "models--org--tiny" / "snapshots"
    snapshots.mkdir(parents=True)
    model_path = _sharded_checkpoint(snapshots / revision)

    snapshot = build_canonical_snapshot(_case(), model_path, tmp_path / "run")

    # The hub snapshot's revision names it, not a hash of its linked files.
    assert snapshot.name == ArtifactIdentity.from_checkpoint(model_path).digest


def test_snapshot_of_a_full_row_rejects_a_nested_symlinked_directory(tmp_path: Path) -> None:
    model_path = _sharded_checkpoint(tmp_path / "model")
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_path / "tokenizer").symlink_to(tokenizer, target_is_directory=True)

    with pytest.raises(ValueError, match="nested symlinked directories"):
        build_canonical_snapshot(_case(), model_path, tmp_path / "run")


def _copy_of(snapshot: Path, destination: Path) -> Path:
    """Copy a snapshot's files, following its symlinks, into a plain directory."""
    destination.mkdir()
    for path in snapshot.iterdir():
        (destination / path.name).write_bytes(path.read_bytes())
    return destination
