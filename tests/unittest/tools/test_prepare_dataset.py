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

import errno
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
from utils.llm_data import llm_models_root

pytestmark = pytest.mark.cpu_only

# Constants for test configuration
_DEFAULT_NUM_REQUESTS = 3
_DEFAULT_INPUT_MEAN = 100
_DEFAULT_INPUT_STDEV = 10
_DEFAULT_OUTPUT_MEAN = 100
_DEFAULT_OUTPUT_STDEV = 10
_TEST_TASK_IDS = [0, 1, 2]
_TOKENIZER_SUBPATH = "llama-models-v2/tinyllama-tarot-v1/"


class TestPrepareDatasetLora:
    """
    Test suite for the trtllm-bench prepare-dataset LoRA metadata generation
    functionality.

    This test class validates that trtllm-bench prepare-dataset correctly
    generates LoRA request metadata when LoRA-specific parameters are provided.
    It covers both fixed task ID and random task ID scenarios.
    """

    @pytest.fixture
    def temp_lora_dir(self) -> str:
        """
        Create a temporary LoRA directory structure for testing.

        Creates a temporary directory with subdirectories for each test task
        ID, simulating the expected LoRA adapter directory structure.

        Returns:
            str: Path to the temporary LoRA directory
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            lora_dir = Path(temp_dir) / "loras"
            # Create dummy LoRA adapter directories for each test task ID
            for task_id in _TEST_TASK_IDS:
                task_dir = lora_dir / str(task_id)
                task_dir.mkdir(parents=True, exist_ok=True)
            yield str(lora_dir)

    def _build_base_command(self, output_path: Path) -> List[str]:
        """
        Build the base command for running trtllm-bench prepare-dataset.

        Args:
            output_path: Path to the output dataset file

        Returns:
            List[str]: Base command components

        Raises:
            pytest.skip: If LLM_MODELS_ROOT is not available
        """
        cmd = ["trtllm-bench"]

        # Add required tokenizer argument
        model_cache = llm_models_root()
        if model_cache is None:
            pytest.skip("LLM_MODELS_ROOT not available")

        tokenizer_dir = model_cache / _TOKENIZER_SUBPATH
        cmd.extend(["--model", str(tokenizer_dir)])

        # Write to a file via --output rather than --stdout: trtllm-bench prints
        # an import-time banner on stdout that would corrupt the parsed output.
        cmd.extend(["prepare-dataset", "--output", f"{output_path}"])

        return cmd

    def _add_lora_arguments(self, cmd: List[str], **kwargs) -> None:
        """
        Add LoRA-specific arguments to the command.

        Args:
            cmd: Command list to modify in-place
            **kwargs: Keyword arguments containing LoRA parameters
        """
        if "lora_dir" in kwargs:
            cmd.extend(["--lora-dir", kwargs["lora_dir"]])
        if "task_id" in kwargs:
            cmd.extend(["--task-id", str(kwargs["task_id"])])
        if "rand_task_id" in kwargs:
            min_id, max_id = kwargs["rand_task_id"]
            cmd.extend(["--rand-task-id", str(min_id), str(max_id)])

    def _add_synthetic_data_arguments(self, cmd: List[str]) -> None:
        """
        Add synthetic data generation arguments to the command.

        Args:
            cmd: Command list to modify in-place
        """
        cmd.extend([
            "token-norm-dist", "--num-requests",
            str(_DEFAULT_NUM_REQUESTS), "--input-mean",
            str(_DEFAULT_INPUT_MEAN), "--input-stdev",
            str(_DEFAULT_INPUT_STDEV), "--output-mean",
            str(_DEFAULT_OUTPUT_MEAN), "--output-stdev",
            str(_DEFAULT_OUTPUT_STDEV)
        ])

    def _run_prepare_dataset(self, **kwargs) -> str:
        """
        Execute trtllm-bench prepare-dataset with specified parameters and capture
        output.

        Args:
            llm_root: Path to the TensorRT LLM root directory
            **kwargs: Keyword arguments for LoRA configuration

        Returns:
            str: Standard output from the executed command

        Raises:
            subprocess.CalledProcessError: If the command execution fails
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "dataset.jsonl"
            cmd = self._build_base_command(output_path)
            self._add_lora_arguments(cmd, **kwargs)
            self._add_synthetic_data_arguments(cmd)

            # Execute command and capture output
            subprocess.run(cmd, check=True, cwd=temp_dir, timeout=300)

            data = ""
            with open(output_path, "r") as f:
                data = f.read()

            return data

    def _parse_json_output(self, output: str) -> List[Dict[str, Any]]:
        """
        Parse JSON lines from the prepare-dataset output.

        Args:
            output: Raw stdout output containing JSON lines

        Returns:
            List[Dict[str, Any]]: Parsed JSON data objects
        """
        lines = output.strip().split('\n')
        json_data = []

        for line in lines:
            if line.strip():
                try:
                    data = json.loads(line)
                    json_data.append(data)
                except json.JSONDecodeError:
                    # Skip non-JSON lines (such as debug prints)
                    continue

        return json_data

    def _validate_lora_request(self,
                               lora_request: Dict[str, Any],
                               expected_lora_dir: str,
                               task_id_range: Tuple[int, int] = None) -> None:
        """Validate LoRA request structure and content."""
        # Check required fields
        required_fields = ["lora_name", "lora_int_id", "lora_path"]
        for field in required_fields:
            assert field in lora_request, f"Missing '{field}' in LoRA request"

        task_id = lora_request["lora_int_id"]

        # Validate task ID range if specified
        if task_id_range:
            min_id, max_id = task_id_range
            assert min_id <= task_id <= max_id, (
                f"Task ID {task_id} out of range [{min_id}, {max_id}]")

        # Validate structure
        expected_name = f"lora_{task_id}"
        expected_path = os.path.join(expected_lora_dir, str(task_id))

        assert lora_request["lora_name"] == expected_name, (
            f"Expected LoRA name '{expected_name}', "
            f"got '{lora_request['lora_name']}'")
        assert lora_request["lora_path"] == expected_path, (
            f"Expected LoRA path '{expected_path}', "
            f"got '{lora_request['lora_path']}'")

    @pytest.mark.parametrize("test_params", [
        pytest.param({
            "task_id": 1,
            "description": "fixed task ID"
        },
                     id="fixed_task_id"),
        pytest.param(
            {
                "rand_task_id": (0, 2),
                "description": "random task ID range"
            },
            id="random_task_id")
    ])
    def test_lora_metadata_generation(self, temp_lora_dir: str,
                                      test_params: Dict) -> None:
        """Test LoRA metadata generation with various configurations."""
        # Extract test parameters
        task_id = test_params.get("task_id")
        rand_task_id = test_params.get("rand_task_id")
        description = test_params["description"]

        # Run prepare_dataset
        kwargs = {"lora_dir": temp_lora_dir}
        if task_id is not None:
            kwargs["task_id"] = task_id
        if rand_task_id is not None:
            kwargs["rand_task_id"] = rand_task_id

        output = self._run_prepare_dataset(**kwargs)
        json_data = self._parse_json_output(output)

        assert len(json_data) > 0, f"No JSON data generated for {description}"

        # Validate LoRA requests
        for i, item in enumerate(json_data):
            assert "lora_request" in item, (
                f"Missing 'lora_request' in JSON entry {i} for {description}")
            self._validate_lora_request(item["lora_request"],
                                        temp_lora_dir,
                                        task_id_range=rand_task_id)


@pytest.mark.parametrize("rand_task_id", [None, (1, 5)])
def test_synthetic_dataset_token_generation_order(monkeypatch, rand_task_id):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from click.testing import CliRunner

    import tensorrt_llm.bench.dataset.prepare_synthetic_data as synthetic

    tokenizer = Mock(vocab_size=32)
    tokenizer.encode.return_value = [0]
    args = SimpleNamespace(tokenizer=tokenizer,
                           random_seed=17,
                           task_id=-1,
                           rand_task_id=rand_task_id,
                           lora_dir="/adapters",
                           output=None)
    rows = []

    def consume(dataset, output, **kwargs):
        for row in dataset:
            rows.append(json.loads(row))
            if rand_task_id is None and len(rows) == 1:
                assert tokenizer.encode.call_count == 1

    monkeypatch.setattr(synthetic, "write_dataset_to_file", consume)
    result = CliRunner().invoke(synthetic.token_norm_dist, [
        "--num-requests", "3", "--input-mean", "4", "--input-stdev", "0",
        "--output-mean", "8", "--output-stdev", "0"
    ],
                                obj=args)
    assert result.exit_code == 0, result.exception
    assert len(rows) == 3
    if rand_task_id is not None:
        assert [row["lora_request"]["lora_int_id"]
                for row in rows] == [5, 3, 4]


@pytest.mark.parametrize("task_id", [-1, 3])
@pytest.mark.parametrize("existing", [False, True])
def test_synthetic_dataset_preserves_output_on_token_error(
        tmp_path, task_id, existing):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tensorrt_llm.bench.dataset import prepare_synthetic_data as synthetic

    output = tmp_path / "data.jsonl"
    if existing:
        output.write_text("previous dataset\n")
    tokenizer = Mock(vocab_size=32)
    tokenizer.encode.side_effect = [[0], ValueError("invalid token")]
    args = SimpleNamespace(tokenizer=tokenizer,
                           random_seed=17,
                           task_id=task_id,
                           rand_task_id=None,
                           lora_dir="/adapters",
                           output=output)

    with pytest.raises(ValueError, match="invalid token"):
        synthetic.token_norm_dist.main([
            "--num-requests", "2", "--input-mean", "4", "--input-stdev", "0",
            "--output-mean", "8", "--output-stdev", "0"
        ],
                                       obj=args,
                                       standalone_mode=False)
    if existing:
        assert output.read_text() == "previous dataset\n"
    else:
        assert not output.exists()


@pytest.mark.parametrize("distribution", ["norm", "unif"])
@pytest.mark.parametrize("task_id,rand_task_id", [(-1, None), (3, None),
                                                  (-1, (1, 5))])
@pytest.mark.parametrize("existing", [False, True])
def test_synthetic_dataset_stages_file_and_matches_stdout(
        tmp_path, distribution, task_id, rand_task_id, existing):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from click.testing import CliRunner

    from tensorrt_llm.bench.dataset import prepare_synthetic_data as synthetic

    output = tmp_path / "data.jsonl"
    if existing:
        output.write_bytes(b"previous dataset\n")

    def encode(_, add_special_tokens):
        assert not add_special_tokens
        if existing:
            assert output.read_bytes() == b"previous dataset\n"
        else:
            assert not output.exists()
        return [0]

    tokenizer = Mock(vocab_size=32)
    tokenizer.encode.side_effect = encode
    args = SimpleNamespace(tokenizer=tokenizer,
                           random_seed=17,
                           task_id=task_id,
                           rand_task_id=rand_task_id,
                           lora_dir="/adapters",
                           output=None)
    if distribution == "norm":
        command = synthetic.token_norm_dist
        options = [
            "--input-mean", "4", "--input-stdev", "0", "--output-mean", "8",
            "--output-stdev", "0"
        ]
    else:
        command = synthetic.token_unif_dist
        options = [
            "--input-min", "4", "--input-max", "4", "--output-min", "8",
            "--output-max", "8"
        ]
    options += ["--num-requests", "3"]
    expected = CliRunner().invoke(command, options, obj=args)
    assert expected.exit_code == 0, expected.exception
    args.output = output
    actual = CliRunner().invoke(command, options, obj=args)
    assert actual.exit_code == 0, actual.exception
    assert output.read_bytes() == expected.stdout.encode()
    assert len(output.read_bytes().splitlines()) == 3


def test_synthetic_dataset_stdout_empty_on_token_error(capsys):
    from tensorrt_llm.bench.dataset.utils import write_dataset_to_file

    def rows():
        yield "first"
        raise ValueError("invalid token")

    with pytest.raises(ValueError, match="invalid token"):
        write_dataset_to_file(rows(), None, stage_rows=True)
    assert capsys.readouterr().out == ""


def test_synthetic_dataset_publishes_new_file_without_copy(tmp_path, monkeypatch):
    from tensorrt_llm.bench.dataset import utils

    probe = tmp_path / "probe"
    link = tmp_path / "probe-link"
    probe.touch()
    try:
        os.link(probe, link)
    except OSError as error:
        if error.errno in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
            pytest.skip(f"hard links unavailable: {error}")
        raise
    link.unlink()
    probe.unlink()

    def unexpected(*args, **kwargs):
        pytest.fail("a new file should require no readback or second copy")

    monkeypatch.setattr(utils.tempfile, "TemporaryFile", unexpected)
    monkeypatch.setattr(utils.shutil, "copyfileobj", unexpected)
    output = tmp_path / "data.jsonl"
    utils.write_dataset_to_file(["first", "second"], output, stage_rows=True)
    assert output.read_text() == "first\nsecond\n"
    assert list(tmp_path.iterdir()) == [output]


def test_synthetic_dataset_preserves_link_target(tmp_path):
    from tensorrt_llm.bench.dataset.utils import write_dataset_to_file

    target = tmp_path / "target"
    target.write_text("previous\n")
    link = tmp_path / "output"
    link.symlink_to(target)
    inode = target.stat().st_ino
    write_dataset_to_file(["updated"], link, stage_rows=True)
    assert link.is_symlink()
    assert target.stat().st_ino == inode
    assert target.read_text() == "updated\n"


def test_synthetic_dataset_preserves_concurrent_symlink(tmp_path, monkeypatch):
    from tensorrt_llm.bench.dataset import utils

    target = tmp_path / "target"
    target.write_text("old\n")
    output = tmp_path / "output"
    link = os.link

    def create_concurrently(source, destination):
        destination.symlink_to(target)
        link(source, destination)

    monkeypatch.setattr(os, "link", create_concurrently)
    utils.write_dataset_to_file(["new"], output, stage_rows=True)
    assert output.is_symlink()
    assert target.read_text() == "new\n"


@pytest.mark.parametrize("error_number", [errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM])
def test_synthetic_dataset_falls_back_without_hard_links(tmp_path, monkeypatch, error_number):
    from tensorrt_llm.bench.dataset.utils import write_dataset_to_file

    def unsupported(*args, **kwargs):
        raise OSError(error_number, "hard links unavailable")

    monkeypatch.setattr(os, "link", unsupported)
    output = tmp_path / "data.jsonl"
    write_dataset_to_file(["first", "second"], output, stage_rows=True)
    assert output.read_bytes() == b"first\nsecond\n"
    assert list(tmp_path.iterdir()) == [output]


def test_synthetic_dataset_staged_stdout_preserves_encoding(monkeypatch):
    import io
    import sys

    from tensorrt_llm.bench.dataset.utils import write_dataset_to_file

    data = io.BytesIO()
    stdout = io.TextIOWrapper(data, encoding="ascii", errors="backslashreplace")
    monkeypatch.setattr(sys, "stdout", stdout)
    row = "adapter-\udcff\rpath"
    write_dataset_to_file([row], None, stage_rows=True)
    stdout.flush()
    assert data.getvalue() == (row + "\n").encode("ascii", errors="backslashreplace")


@pytest.mark.skipif(os.name != "posix", reason="POSIX creation mask")
@pytest.mark.parametrize("fallback", [False, True])
def test_synthetic_dataset_respects_restrictive_umask(tmp_path, monkeypatch, fallback):
    from tensorrt_llm.bench.dataset.utils import write_dataset_to_file

    if fallback:
        def unsupported(*args, **kwargs):
            raise OSError(errno.EOPNOTSUPP, "hard links unavailable")
        monkeypatch.setattr(os, "link", unsupported)

    output = tmp_path / "dataset"
    previous_mask = os.umask(0o777)
    try:
        write_dataset_to_file(["complete"], output, stage_rows=True)
    finally:
        os.umask(previous_mask)

    assert output.stat().st_mode & 0o777 == 0
    output.chmod(0o600)
    assert output.read_bytes() == b"complete\n"
    assert list(tmp_path.iterdir()) == [output]
