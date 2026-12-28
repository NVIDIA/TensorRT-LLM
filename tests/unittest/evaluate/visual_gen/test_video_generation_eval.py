# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from tensorrt_llm.evaluate.visual_gen import evaluators
from tensorrt_llm.evaluate.visual_gen import video_generation_eval as cli

pytestmark = pytest.mark.cpu_only


def test_llm_eval_import_does_not_load_visual_gen_runtime() -> None:
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env.pop("FA_DISABLE_2CTA", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sys; import tensorrt_llm.commands.eval; "
            "assert 'tensorrt_llm._torch.visual_gen' not in sys.modules; "
            "assert 'FA_DISABLE_2CTA' not in os.environ",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_reference_paths_resolve_relative_to_yaml(tmp_path, monkeypatch):
    directory = tmp_path / "baselines"
    directory.mkdir()
    for index in range(100):
        (directory / f"{index:04d}.mp4").touch()
    ids = [f"prompt-{index}" for index in range(100)]
    monkeypatch.setattr(evaluators, "LPIPSVideoEvaluator", lambda refs, net, device: refs)
    result = evaluators.build_video_evaluator(
        "lpips", {"reference_dir": "baselines"}, tmp_path, ids
    )
    assert result == {
        prompt_id: directory / f"{index:04d}.mp4" for index, prompt_id in enumerate(ids)
    }


@pytest.mark.parametrize(
    "config,ids,message",
    [
        ({"reference_dir": []}, ["fox"], "reference_dir must be a non-empty"),
        ({"reference_dir": "missing"}, ["fox"], "reference_dir is not an existing"),
        ({"reference_dir": "."}, ["fox"], "Missing artifacts"),
        ({"reference_dir": "."}, ["fox", "fox"], "Prompt IDs must be unique"),
        ({"reference_dir": ".", "unknown": 1}, ["fox"], "Unknown LPIPS options"),
    ],
)
def test_invalid_reference_config_fails_before_loading_model(
    tmp_path, config, ids, message, monkeypatch
):
    if message != "Missing artifacts":
        (tmp_path / "0000.mp4").touch()
        (tmp_path / "0001.mp4").touch()

    def fail(*args):
        raise AssertionError("Must validate before loading LPIPS")

    monkeypatch.setattr(evaluators, "LPIPSVideoEvaluator", fail)
    with pytest.raises(click.BadParameter, match=message):
        evaluators.build_video_evaluator("lpips", config, tmp_path, ids)


@pytest.mark.parametrize("seed", [None, 0, 123])
def test_cli_generates_scores_and_closes_runtimes(tmp_path, monkeypatch, seed):
    from tensorrt_llm.visual_gen import VisualGenParams

    params = VisualGenParams(seed=seed)
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([{"id": "fox", "prompt": "A fox"}]))
    options = tmp_path / "lpips.yaml"
    options.write_text("reference_dir: baselines")
    closed = []
    metric = SimpleNamespace(
        evaluate=lambda *args: {"lpips": 0.1}, close=lambda: closed.append("metric")
    )
    item = SimpleNamespace(error=None, video=True, save=lambda path: path.write_bytes(b"video"))
    generator = SimpleNamespace(
        generate=lambda **kwargs: [item]
        if kwargs["params"].seed == (42 if seed is None else seed)
        else [],
        close=lambda: closed.append("generator"),
    )
    monkeypatch.setattr(cli, "build_video_evaluator", lambda *args, **kwargs: metric)
    monkeypatch.setattr(cli, "build_visual_generator", lambda *args: (generator, params))
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--prompts",
            str(prompts),
            "--evaluator-options",
            str(options),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        obj={"model": "model"},
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out/results.json").read_text())
    assert payload["aggregate_scores"] == {"lpips": 0.1}
    assert params.seed == (42 if seed is None else seed)
    assert payload["generation_params"]["seed"] == params.seed
    assert payload["results"][0]["id"] == "fox"
    assert closed == ["generator", "metric"]
    assert (tmp_path / "out/generated_videos/0000.mp4").read_bytes() == b"video"


def test_video_subcommand_does_not_construct_text_llm(monkeypatch):
    import tensorrt_llm.commands.eval as root

    def fail(*args, **kwargs):
        raise AssertionError("Text LLM must not be constructed")

    monkeypatch.setattr(root, "PyTorchLLM", fail)
    result = CliRunner().invoke(root.main, ["--model", "model", "video_generation_eval", "--help"])
    assert result.exit_code == 0, result.output
    assert "--evaluator-options" in result.output


@pytest.mark.parametrize(
    "failure",
    [None, "frames", "shape", "fps", "empty", "nonfinite", "generated_open", "reference_open"],
)
def test_lpips_frame_pairing(tmp_path, monkeypatch, failure):
    import sys

    import numpy as np
    import torch

    frames = [np.zeros((8, 8, 3), dtype=np.uint8)]
    baseline = list(frames)
    if failure == "frames":
        baseline += frames
    elif failure == "shape":
        baseline = [np.zeros((9, 8, 3), dtype=np.uint8)]
    elif failure == "empty":
        frames, baseline = [], []
    released = []

    class Capture:
        def __init__(self, path):
            self.reference = path.endswith("reference.mp4")
            self.frames = iter(baseline if self.reference else frames)

        def isOpened(self):
            return not (
                failure == "reference_open" if self.reference else failure == "generated_open"
            )

        def get(self, key):
            return 30 if self.reference and failure == "fps" else 24

        def read(self):
            frame = next(self.frames, None)
            return frame is not None, frame

        def release(self):
            released.append(self.reference)

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            VideoCapture=Capture,
            CAP_PROP_FPS=1,
            COLOR_BGR2RGB=2,
            cvtColor=lambda frame, code: frame.copy(),
        ),
    )
    metric = evaluators.LPIPSVideoEvaluator.__new__(evaluators.LPIPSVideoEvaluator)
    metric.references = {"fox": tmp_path / "reference.mp4"}
    metric.device = "cpu"
    metric.model = lambda actual, expected: (
        torch.tensor(float("nan"))
        if failure == "nonfinite"
        else torch.mean((actual - expected) ** 2)
    )
    if failure:
        with pytest.raises(ValueError) as raised:
            metric.evaluate("fox", "A fox", tmp_path / "generated.mp4")
        message = str(raised.value)
        assert str(tmp_path / "generated.mp4") in message
        assert str(tmp_path / "reference.mp4") in message
        assert "frame_index=" in message
        expected = {
            "frames": "after 1 paired frames",
            "shape": "(8, 8, 3) vs (9, 8, 3)",
            "fps": "generated 24 fps vs reference 30 fps",
            "empty": "Empty video pair",
            "nonfinite": "Non-finite LPIPS score: nan",
            "generated_open": "Cannot open generated video",
            "reference_open": "Cannot open reference video",
        }
        assert expected[failure] in message
    else:
        assert metric.evaluate("fox", "A fox", tmp_path / "generated.mp4") == {"lpips": 0.0}
    assert len(released) == 2


@pytest.mark.parametrize("strict_pairing", [False, True])
def test_shared_lpips_normalization_and_mean(tmp_path, monkeypatch, strict_pairing):
    import sys

    import numpy as np
    import torch

    from tensorrt_llm.evaluate.visual_gen.lpips import score_video_files

    generated = tmp_path / "generated.mp4"
    reference = tmp_path / "reference.mp4"
    generated.touch()
    reference.touch()
    black = np.zeros((8, 8, 3), dtype=np.uint8)
    white = np.full_like(black, 255)
    calls = []
    released = []

    class Capture:
        def __init__(self, path):
            self.frames = iter([black, white] if path == str(generated) else [black, black])

        def isOpened(self):
            return True

        def get(self, key):
            return 24

        def read(self):
            frame = next(self.frames, None)
            return frame is not None, frame

        def release(self):
            released.append(True)

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            VideoCapture=Capture,
            CAP_PROP_FPS=1,
            COLOR_BGR2RGB=2,
            cvtColor=lambda frame, code: frame.copy(),
        ),
    )

    def model(actual, expected):
        calls.append(actual.shape[0])
        assert actual.dtype == torch.float32
        assert expected.min() == -1 and expected.max() == -1
        return ((actual - expected) ** 2).mean(dim=(1, 2, 3))

    assert (
        score_video_files(model, generated, reference, "cpu", strict_pairing=strict_pairing) == 2.0
    )
    assert calls == ([1, 1] if strict_pairing else [2])
    assert len(released) == 2


def test_script_scoring_preserves_shorter_video_pairing(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    import torch

    script = (
        Path(__file__).resolve().parents[4]
        / "scripts/visualgen_eval/visual_gen_lpips_score_eval.py"
    )
    spec = importlib.util.spec_from_file_location("lpips_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scoring = module._scoring
    assert module._score_video_files is scoring.score_video_files
    assert module._score_images is scoring.score_images
    assert module._make_lpips_model is scoring.make_lpips_model
    assert module._to_lpips_tensor is scoring._to_lpips_tensor
    assert module._decode_video_to_lpips_batch is scoring._decode_video_to_lpips_batch
    assert module._validate_paired_video_shapes is scoring._validate_paired_video_shapes

    monkeypatch.setattr(
        scoring,
        "_decode_video_to_lpips_batch",
        lambda path, device: torch.ones(2, 3, 8, 8)
        if path.name == "generated.mp4"
        else torch.zeros(3, 3, 8, 8),
    )

    def model(actual, expected):
        assert actual.shape == expected.shape == (2, 3, 8, 8)
        return ((actual - expected) ** 2).mean(dim=(1, 2, 3))

    assert (
        module._score_video_files(
            model, tmp_path / "generated.mp4", tmp_path / "reference.mp4", "cpu"
        )
        == 1.0
    )


def test_script_scores_without_importing_trtllm(tmp_path):
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[4]
        / "scripts/visualgen_eval/visual_gen_lpips_score_eval.py"
    )
    code = textwrap.dedent("""\
        import importlib.abc
        import runpy
        import sys
        from pathlib import Path

        import cv2
        import numpy as np
        import torch
        from PIL import Image

        class BlockTRTLLM(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "tensorrt_llm" or fullname.startswith("tensorrt_llm."):
                    raise AssertionError("Standalone scoring imported TRTLLM")

        sys.meta_path.insert(0, BlockTRTLLM())
        helpers = runpy.run_path(sys.argv[1])
        image = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))
        tensor = helpers["_to_lpips_tensor"](image, "cpu")
        assert tensor.shape == (1, 3, 32, 32)
        helpers["_validate_paired_video_shapes"](tensor, tensor)
        model = lambda a, b: ((a - b) ** 2).mean(dim=(1, 2, 3))
        assert helpers["_score_images"](model, image, image, "cpu") == 0.0
        video = Path(sys.argv[2]) / "video.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 24, (32, 32))
        assert writer.isOpened()
        writer.write(np.array(image))
        writer.release()
        assert helpers["_decode_video_to_lpips_batch"](video, "cpu").shape == (1, 3, 32, 32)
        assert helpers["_score_video_files"](model, video, video, "cpu") == 0.0
        assert "tensorrt_llm" not in sys.modules
        """)
    result = subprocess.run(
        [sys.executable, "-c", code, str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_existing_videos_skip_model_loading(tmp_path, monkeypatch):
    import tensorrt_llm.commands.eval as root

    references = tmp_path / "baselines"
    videos = tmp_path / "existing"
    references.mkdir()
    videos.mkdir()
    for index in range(2):
        (references / f"{index:04d}.mp4").write_bytes(b"reference")
        (videos / f"{index:04d}.mp4").write_bytes(b"existing")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("A fox\nA cat\n")
    options = tmp_path / "lpips.yaml"
    options.write_text("reference_dir: baselines\ngenerated_dir: existing\n")
    seen = []
    closed = []

    def fail(*args, **kwargs):
        raise AssertionError("Must not construct a generator")

    def evaluate(prompt_id, prompt, path):
        seen.append(path)
        return {"lpips": float(prompt_id)}

    monkeypatch.setattr(root, "PyTorchLLM", fail)
    monkeypatch.setattr(cli, "build_visual_generator", fail)
    monkeypatch.setattr(
        evaluators,
        "LPIPSVideoEvaluator",
        lambda *args: SimpleNamespace(evaluate=evaluate, close=lambda: closed.append(True)),
    )
    result = CliRunner().invoke(
        root.main,
        [
            "--model",
            "unused-model",
            "video_generation_eval",
            "--prompts",
            str(prompts),
            "--evaluator-options",
            str(options),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen == [videos / "0000.mp4", videos / "0001.mp4"]
    payload = json.loads((tmp_path / "out/results.json").read_text())
    assert payload["aggregate_scores"] == {"lpips": 0.5}
    assert payload["generator_model"] is None
    assert payload["results"][0]["video_path"] == str(videos / "0000.mp4")
    assert not (tmp_path / "out/generated_videos").exists()
    assert (videos / "0000.mp4").read_bytes() == b"existing"
    assert closed == [True]


@pytest.mark.parametrize("generated_dir", ["missing", "existing", ""])
def test_missing_existing_videos_fail_before_loading_models(tmp_path, monkeypatch, generated_dir):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox\n")
    (tmp_path / "existing").mkdir()
    options = tmp_path / "lpips.yaml"
    options.write_text(f"reference_dir: baselines\ngenerated_dir: '{generated_dir}'\n")

    def fail(*args):
        raise AssertionError("Must validate before loading models")

    monkeypatch.setattr(cli, "build_video_evaluator", fail)
    monkeypatch.setattr(cli, "build_visual_generator", fail)
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--prompts",
            str(prompts),
            "--evaluator-options",
            str(options),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        obj={"model": "unused-model"},
    )
    assert result.exit_code == 2, result.output
    assert "generated_dir" in result.output or "Missing artifacts" in result.output


@pytest.mark.parametrize("existing", [False, True])
def test_video_eval_requires_root_model(tmp_path, existing):
    import tensorrt_llm.commands.eval as root

    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox\n")
    options = tmp_path / "lpips.yaml"
    options.write_text(
        "reference_dir: baselines\n" + ("generated_dir: existing\n" if existing else "")
    )
    result = CliRunner().invoke(
        root.main,
        [
            "video_generation_eval",
            "--prompts",
            str(prompts),
            "--evaluator-options",
            str(options),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 2
    assert "Missing option" in result.output
    assert "--model" in result.output


def test_other_evaluators_still_require_model():
    import tensorrt_llm.commands.eval as root

    result = CliRunner().invoke(root.main, ["image_generation_eval"])
    assert result.exit_code == 2
    assert "--model" in result.output


@pytest.mark.parametrize(
    "alias,planned",
    [
        ("direct", False),
        ("symlink", False),
        ("hardlink", False),
        ("cross_index", False),
        ("missing", True),
        ("symlink", True),
        ("hardlink", True),
    ],
)
def test_generation_cannot_overwrite_references(tmp_path, monkeypatch, alias, planned):
    references = tmp_path / "reference"
    references.mkdir()
    baseline = references / "0000.mp4"
    baseline.write_bytes(b"baseline")
    output = tmp_path / "generated"
    output.mkdir()
    target = output / "0000.mp4"
    if alias in ("direct", "missing"):
        target = baseline
        if alias == "missing":
            baseline.unlink()
    elif alias == "symlink":
        target.symlink_to(baseline)
    elif alias == "hardlink":
        target.hardlink_to(baseline)
    else:
        target = references / "0001.mp4"
        target.write_bytes(b"second baseline")

    def fail(*args):
        raise AssertionError("Must reject overlap before loading LPIPS")

    monkeypatch.setattr(evaluators, "LPIPSVideoEvaluator", fail)
    ids = ["first", "second"] if alias == "cross_index" else ["first"]
    with pytest.raises(click.BadParameter, match="would overwrite a reference artifact"):
        evaluators.build_video_evaluator(
            "lpips",
            {"reference_dir": "reference"},
            tmp_path,
            ids,
            output_paths=[target],
            planned_references=[baseline] if planned else None,
        )
    if alias != "missing":
        assert baseline.read_bytes() == b"baseline"


def test_existing_video_self_comparison_is_allowed(tmp_path, monkeypatch):
    path = tmp_path / "0000.mp4"
    path.touch()
    monkeypatch.setattr(evaluators, "LPIPSVideoEvaluator", lambda refs, net, device: refs)
    assert evaluators.build_video_evaluator("lpips", {"reference_dir": "."}, tmp_path, ["0"]) == {
        "0": path
    }


@pytest.mark.parametrize("value", [0, 1, 2, 128, 255])
@pytest.mark.parametrize("kind", ["numpy", "pil", "torch"])
def test_integer_image_normalization(value, kind):
    import numpy as np
    import torch
    from PIL import Image

    from tensorrt_llm.evaluate.visual_gen.lpips import _to_lpips_tensor

    image = np.full((8, 8, 3), value, dtype=np.uint8)
    if kind == "pil":
        image = Image.fromarray(image)
    elif kind == "torch":
        image = torch.from_numpy(image)
    result = _to_lpips_tensor(image, "cpu")
    assert torch.allclose(result, torch.full_like(result, value / 255 * 2 - 1), atol=1e-7)


def test_partial_scores_survive_later_failure(tmp_path, monkeypatch):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("first\nsecond\n")
    options = tmp_path / "options.yaml"
    options.write_text("reference_dir: .\ngenerated_dir: .\n")
    for index in range(2):
        (tmp_path / f"{index:04d}.mp4").touch()
    output = tmp_path / "out"
    output.mkdir()
    (output / "results.json").write_text('{"stale": true}')
    closed = []

    def evaluate(prompt_id, prompt, path):
        if prompt_id == "1":
            raise ValueError("second video failed")
        return {"lpips": 0.1}

    monkeypatch.setattr(
        cli,
        "build_video_evaluator",
        lambda *args, **kwargs: SimpleNamespace(
            evaluate=evaluate, close=lambda: closed.append(True)
        ),
    )
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--prompts",
            str(prompts),
            "--evaluator-options",
            str(options),
            "--output-dir",
            str(output),
        ],
        obj={"model": "unused"},
    )
    assert result.exit_code != 0
    assert "Prompt index 1 (id='1'): second video failed" in result.output
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["scores"] == {"lpips": 0.1}
    assert not (output / "results.json").exists()
    assert closed == [True]


@pytest.mark.parametrize("position", ["root", "subcommand"])
def test_generator_config_is_read_once_and_telemetry_is_consumed(tmp_path, monkeypatch, position):
    import builtins

    import tensorrt_llm.commands.eval as root
    import tensorrt_llm.evaluate.visual_gen.generators as generators

    prompts = tmp_path / "prompts.txt"
    prompts.write_text("fox\n")
    options = tmp_path / "options.yaml"
    options.write_text("reference_dir: .\n")
    config = tmp_path / "generator.yaml"
    config.write_text(
        "model: ignored-model\ntelemetry_config:\n  disabled: true\ngeneration_params:\n  seed: 123\n"
    )
    original_open = builtins.open
    reads = []

    def open_once(path, *args, **kwargs):
        if str(path) == str(config):
            reads.append(path)
            assert len(reads) == 1, "Generator configuration was read twice"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_once)
    saved = []
    item = SimpleNamespace(error=None, video=True, save=lambda path: saved.append(path))
    from tensorrt_llm.visual_gen import VisualGenParams

    params = VisualGenParams()
    generator = SimpleNamespace(
        default_params=params, generate=lambda **kwargs: [item], close=lambda: None
    )
    monkeypatch.setattr(generators, "VisualGenGeneratorBackend", lambda **kwargs: generator)
    monkeypatch.setattr(
        cli,
        "build_video_evaluator",
        lambda *args, **kwargs: SimpleNamespace(
            evaluate=lambda *args: {"lpips": 0.0}, close=lambda: None
        ),
    )
    config_args = ["--config", str(config)]
    result = CliRunner().invoke(
        root.main,
        [
            "--model",
            "unused",
            *(config_args if position == "root" else []),
            "video_generation_eval",
            *(config_args if position == "subcommand" else []),
            "--prompts",
            str(prompts),
            "--evaluator-options",
            str(options),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "ignoring model 'ignored-model' in --config" in result.output
    assert "using --model 'unused' for target generation" in result.output
    assert len(reads) == 1 and len(saved) == 1
    assert params.seed == 123


def test_root_config_does_not_break_subcommand_help(tmp_path):
    import tensorrt_llm.commands.eval as root

    result = CliRunner().invoke(
        root.main,
        [
            "--model",
            "unused",
            "--config",
            str(tmp_path / "missing.yaml"),
            "video_generation_eval",
            "--help",
        ],
    )
    assert result.exit_code == 0, result.output


def test_script_lpips_failure_precedes_generator_initialization(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    import tensorrt_llm

    script = (
        Path(__file__).resolve().parents[4]
        / "scripts/visualgen_eval/visual_gen_lpips_score_eval.py"
    )
    spec = importlib.util.spec_from_file_location("lpips_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.torch, "use_deterministic_algorithms", lambda *args: None)
    monkeypatch.setattr(module, "_load_yaml", lambda *args: {})
    monkeypatch.setattr(module, "_load_json", lambda *args: {})
    monkeypatch.setattr(
        module,
        "_normalize_dataset",
        lambda *args: ([{"generated_path": None, "media_type": "image"}], None, None, "alex"),
    )
    monkeypatch.setattr(module, "_resolve_model", lambda *args: "unused")

    def fail_lpips(*args):
        raise ImportError("missing LPIPS")

    def fail_generator(*args, **kwargs):
        pytest.fail("Must load LPIPS before allocating generator")

    monkeypatch.setattr(module, "_make_lpips_model", fail_lpips)
    monkeypatch.setattr(tensorrt_llm, "VisualGen", fail_generator)
    args = SimpleNamespace(
        config=tmp_path / "config.yaml",
        dataset=tmp_path / "dataset.json",
        threshold=None,
        lpips_net=None,
        model="unused",
        model_root=None,
        output_dir=None,
    )
    with pytest.raises(ImportError, match="missing LPIPS"):
        module._evaluate(args)


@pytest.mark.parametrize("metric", ["psnr", "ssim"])
def test_pixel_metric_known_values_and_rgb(metric):
    import math

    import numpy as np

    from tensorrt_llm.evaluate.visual_gen.pixel_metrics import score_frame

    black = np.zeros((16, 16, 3), dtype=np.uint8)
    white = np.full_like(black, 255)
    assert score_frame(black, black, metric) == pytest.approx(120 if metric == "psnr" else 1)
    assert score_frame(white, black, metric) == pytest.approx(
        0 if metric == "psnr" else 0.01**2 / (1 + 0.01**2)
    )
    red = black.copy()
    red[..., 0] = 255
    assert score_frame(red, black, metric) == pytest.approx(
        10 * math.log10(3) if metric == "psnr" else (2 + 0.01**2 / (1 + 0.01**2)) / 3
    )


def test_ssim_spatial_structure():
    import numpy as np

    from tensorrt_llm.evaluate.visual_gen.pixel_metrics import score_frame

    pattern = np.zeros((24, 24, 3), dtype=np.uint8)
    pattern[::2] = 255
    # Same global mean/variance, opposite local structure.
    assert score_frame(pattern, 255 - pattern, "ssim") < -0.9
    assert score_frame(pattern, pattern, "ssim") == pytest.approx(1)


@pytest.mark.parametrize("bad", ["shape", "dtype", "empty", "small"])
def test_pixel_metric_rejects_invalid_frames(bad):
    import numpy as np

    from tensorrt_llm.evaluate.visual_gen.pixel_metrics import score_frame

    baseline = np.zeros((16, 16, 3), dtype=np.uint8)
    candidate = baseline
    if bad == "shape":
        candidate = baseline[:12]
    elif bad == "dtype":
        candidate = baseline.astype(float)
    elif bad == "empty":
        candidate = baseline = baseline[:0]
    else:
        candidate = baseline = baseline[:8]
    with pytest.raises(ValueError):
        score_frame(candidate, baseline, "ssim")


@pytest.mark.parametrize("metric", ["psnr", "ssim"])
@pytest.mark.parametrize("generate", [False, True])
def test_pixel_metrics_cli_real_videos(tmp_path, monkeypatch, metric, generate):
    import shutil

    import cv2
    import numpy as np

    from tensorrt_llm.evaluate.visual_gen.pixel_metrics import score_frame

    references, candidates = tmp_path / "reference", tmp_path / "candidate"
    references.mkdir()
    candidates.mkdir()

    def write(path, value):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 24, (16, 16))
        assert writer.isOpened()
        try:
            for _ in range(2):
                writer.write(np.full((16, 16, 3), value, dtype=np.uint8))
        finally:
            writer.release()

    for i, value in enumerate([32, 96]):
        write(references / f"{i:04d}.mp4", 0)
        write(candidates / f"{i:04d}.mp4", value)
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("fox\nbeach\n")
    options = tmp_path / "options.yaml"
    options.write_text(
        "reference_dir: reference\n" + ("" if generate else "generated_dir: candidate\n")
    )
    closed = []
    if generate:
        params = SimpleNamespace(seed=None, model_dump=lambda **kwargs: {"seed": 42})

        def generate_video(inputs, params):
            index = ["fox", "beach"].index(inputs[0])
            return [
                SimpleNamespace(
                    error=None,
                    video=True,
                    save=lambda path: shutil.copyfile(candidates / f"{index:04d}.mp4", path),
                )
            ]

        monkeypatch.setattr(
            cli,
            "build_visual_generator",
            lambda *args: (
                SimpleNamespace(generate=generate_video, close=lambda: closed.append(True)),
                params,
            ),
        )
    else:
        monkeypatch.setattr(cli, "build_visual_generator", lambda *args: pytest.fail("offline"))
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--evaluator",
            metric,
            "--prompts",
            str(prompts),
            "--evaluator-options",
            str(options),
            "--output-dir",
            str(tmp_path / "reports"),
        ],
        obj={"model": "unused"},
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "reports/results.json").read_text())
    expected = []
    for index in range(2):
        captures = [
            cv2.VideoCapture(str(folder / f"{index:04d}.mp4"))
            for folder in (candidates, references)
        ]
        try:
            generated, reference = (
                cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB) for cap in captures
            )
            expected.append(score_frame(generated, reference, metric))
        finally:
            for cap in captures:
                cap.release()
    assert [row["scores"][metric] for row in payload["results"]] == pytest.approx(expected)
    assert payload["aggregate_scores"][metric] == pytest.approx(sum(expected) / 2)
    assert len((tmp_path / "reports/results.jsonl").read_text().splitlines()) == 2
    assert closed == ([True] if generate else [])


@pytest.mark.parametrize("metric", ["psnr", "ssim"])
def test_pixel_options_reject_lpips_settings(tmp_path, metric):
    with pytest.raises(click.BadParameter, match="Unknown"):
        evaluators.build_video_evaluator(metric, {"net": "alex"}, tmp_path, ["0"])


_LATENT_METADATA = {"height": "32", "width": "64", "num_frames": "124", "fps": "24"}


def _save_latent_fixture(tensors, path):
    from safetensors.torch import save_file

    save_file(tensors, path, metadata=_LATENT_METADATA)


def test_latent_rmse_modalities_and_precision(tmp_path):
    import torch

    from tensorrt_llm.evaluate.visual_gen.rmse import score_latent_files

    reference, candidate = tmp_path / "ref.safetensors", tmp_path / "test.safetensors"
    _save_latent_fixture(
        {"video_latent": torch.zeros(2, dtype=torch.bfloat16), "audio_latent": torch.ones(3)},
        str(reference),
    )
    _save_latent_fixture(
        {
            "video_latent": torch.tensor([3.0, 4.0], dtype=torch.bfloat16),
            "audio_latent": torch.full((3,), 3.0),
        },
        str(candidate),
    )
    assert score_latent_files(candidate, reference) == pytest.approx(
        {"video_latent_rmse": (12.5**0.5), "audio_latent_rmse": 2.0}
    )
    assert set(score_latent_files(reference, reference).values()) == {0.0}


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"video_latent": [float("nan"), 0.0]}, "NaN"),
        ({"video_latent": []}, "non-empty"),
        ({"video_latent": [1.0]}, "shape mismatch"),
        ({"video": [1.0, 2.0]}, "expected video_latent"),
        ({"video_latent": [1.0, 2.0], "audio_latent": [1.0]}, "modalities differ"),
    ],
)
def test_latent_rmse_rejects_invalid_pairs(tmp_path, bad, message):
    import torch

    from tensorrt_llm.evaluate.visual_gen.rmse import score_latent_files

    reference, candidate = tmp_path / "ref.safetensors", tmp_path / "test.safetensors"
    _save_latent_fixture({"video_latent": torch.zeros(2)}, str(reference))
    _save_latent_fixture({key: torch.tensor(value) for key, value in bad.items()}, str(candidate))
    with pytest.raises(ValueError, match=message):
        score_latent_files(candidate, reference)


def test_cli_generates_latents_for_rmse(tmp_path, monkeypatch):
    import torch

    from tensorrt_llm.visual_gen import VisualGenParams

    baseline = tmp_path / "baseline"
    baseline.mkdir()
    _save_latent_fixture(
        {"video_latent": torch.zeros(2), "audio_latent": torch.ones(2)},
        str(baseline / "0000.safetensors"),
    )
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox")
    options = tmp_path / "rmse.yaml"
    options.write_text("reference_dir: baseline\n")
    target = tmp_path / "target.yaml"
    target.write_text("generation_params:\n  height: 32\n  width: 64\n")
    params = VisualGenParams(height=32, width=64, num_frames=124, frame_rate=24)
    closed = []

    def generate(**kwargs):
        assert kwargs["params"].extra_params["output_type"] == "latent"
        assert kwargs["params"].seed == 42
        return [SimpleNamespace(error=None, video=torch.ones(2), audio=torch.full((2,), 3.0))]

    generator = SimpleNamespace(generate=generate, close=lambda: closed.append(True))
    monkeypatch.setattr(cli, "build_visual_generator", lambda *args: (generator, params))
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--config",
            str(target),
            "--evaluator",
            "rmse",
            "--prompts",
            str(prompts),
            "--evaluator-options",
            str(options),
            "--output-dir",
            str(tmp_path / "output"),
        ],
        obj={"model": "MiniMax-H3"},
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "output/results.json").read_text())
    assert payload["aggregate_scores"] == {"video_latent_rmse": 1.0, "audio_latent_rmse": 2.0}
    assert payload["results"][0]["latent_path"] == "generated_latents/0000.safetensors"
    assert closed == [True]
    options.write_text("reference_dir: baseline\ngenerated_dir: output/generated_latents\n")
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--evaluator",
            "rmse",
            "--prompts",
            str(prompts),
            "--evaluator-options",
            str(options),
            "--output-dir",
            str(tmp_path / "offline"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (
        json.loads((tmp_path / "offline/results.json").read_text())["aggregate_scores"]
        == payload["aggregate_scores"]
    )


@pytest.mark.parametrize(
    "evaluator,retain", [("lpips", True), ("psnr", False), ("ssim", False), ("rmse", False)]
)
def test_reference_generation_two_passes(tmp_path, monkeypatch, evaluator, retain):
    from pathlib import Path

    import torch

    from tensorrt_llm.evaluate.visual_gen import generators
    from tensorrt_llm.visual_gen import VisualGenParams

    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox\nA beach\n")
    reference = tmp_path / "reference.yaml"
    reference.write_text(
        "model: baseline-model\ngeneration_params:\n  seed: 17\n  height: 32\n  width: 64\n"
    )
    target = tmp_path / "target.yaml"
    target.write_text("generation_params:\n  seed: 29\n  height: 32\n  width: 64\n")
    events = []

    def backend(model, args):
        if model == "target-model":
            assert events[-1] == ("close", "baseline-model")
        events.append(("build", model))

        def generate(inputs, params):
            assert params.seed == (17 if model == "baseline-model" else 29)
            assert (params.height, params.width) == (32, 64)
            if evaluator == "rmse":
                assert params.extra_params["output_type"] == "latent"
            prompt = inputs[0]
            events.append(("generate", model, prompt))
            value = {"A fox": 0.0, "A beach": 10.0}[prompt]
            if model == "target-model":
                value += {"A fox": 1.0, "A beach": 3.0}[prompt]
            return [
                SimpleNamespace(
                    error=None,
                    video=torch.full((2, 3), value),
                    audio=torch.full((2, 2), value),
                    save=lambda path: path.write_bytes(b"media"),
                )
            ]

        return SimpleNamespace(
            generate=generate,
            close=lambda: events.append(("close", model)),
            default_params=VisualGenParams(num_frames=124, frame_rate=24),
        )

    monkeypatch.setattr(generators, "VisualGenGeneratorBackend", backend)

    def decoded_metric(refs, name):
        assert list(refs) == ["0", "1"]

        def evaluate(prompt_id, prompt, path):
            assert refs[prompt_id].suffix == ".mp4" and refs[prompt_id].is_file()
            assert path.is_file()
            return {name: 0.25}

        return SimpleNamespace(evaluate=evaluate, close=lambda: None)

    if evaluator == "lpips":
        monkeypatch.setattr(
            evaluators,
            "LPIPSVideoEvaluator",
            lambda refs, net, device: decoded_metric(refs, "lpips"),
        )
    elif evaluator in ("psnr", "ssim"):
        monkeypatch.setattr(evaluators, "PixelVideoEvaluator", decoded_metric)
    args = [
        "--config",
        str(target),
        "--reference-config",
        str(reference),
        "--prompts",
        str(prompts),
        "--evaluator",
        evaluator,
        "--output-dir",
        str(tmp_path / "reports"),
    ]
    if retain:
        args += ["--artifacts-dir", str(tmp_path / "media")]
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command, args, obj={"model": "target-model"}
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "reports/results.json").read_text())
    assert payload["reference_model"] == "baseline-model"
    assert payload["reference_generation_params"]["seed"] == 17
    assert payload["generation_params"]["seed"] == 29
    assert payload["artifacts_retained"] == retain
    assert Path(payload["artifacts_dir"]).exists() == retain
    assert [event for event in events if event[0] == "generate"] == [
        ("generate", "baseline-model", "A fox"),
        ("generate", "baseline-model", "A beach"),
        ("generate", "target-model", "A fox"),
        ("generate", "target-model", "A beach"),
    ]
    assert events[-1] == ("close", "target-model")
    if evaluator == "rmse":
        assert [row["scores"] for row in payload["results"]] == [
            {"video_latent_rmse": 1.0, "audio_latent_rmse": 1.0},
            {"video_latent_rmse": 3.0, "audio_latent_rmse": 3.0},
        ]
        assert payload["aggregate_scores"] == {"video_latent_rmse": 2.0, "audio_latent_rmse": 2.0}
    else:
        assert payload["aggregate_scores"] == {evaluator: 0.25}
    for row in payload["results"]:
        assert Path(row["reference_path"]).exists() == retain
        assert Path(row["latent_path" if evaluator == "rmse" else "video_path"]).exists() == retain


@pytest.mark.parametrize(
    "failure,retain",
    [
        ("reference", False),
        ("target", False),
        ("score", True),
        ("reference_build", False),
        ("target_build", False),
    ],
)
def test_reference_generation_cleans_up_on_failure(tmp_path, monkeypatch, failure, retain):
    from pathlib import Path

    from tensorrt_llm.visual_gen import VisualGenParams

    reference = tmp_path / "reference.yaml"
    reference.write_text("{}")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox")
    closed, artifacts = [], []
    builds = []
    output = tmp_path / "out"
    output.mkdir()
    for report in ("results.json", "results.jsonl"):
        (output / report).write_text('{"stale": true}')

    def build(model, config):
        phase = "reference" if not builds else "target"
        builds.append(phase)
        assert not (output / "results.json").exists()
        assert not (output / "results.jsonl").exists()
        if failure == f"{phase}_build":
            raise RuntimeError("build failed")

        def generate(**kwargs):
            if failure == phase:
                raise RuntimeError("generation failed")

            def save(path):
                artifacts.append(path.parent.parent)
                path.write_bytes(b"media")

            return [SimpleNamespace(error=None, video=True, save=save)]

        return SimpleNamespace(
            generate=generate, close=lambda: closed.append(phase)
        ), VisualGenParams(height=32, width=64, num_frames=124, frame_rate=24)

    def metric(*args, **kwargs):
        def evaluate(*args):
            raise ValueError("scoring failed")

        return SimpleNamespace(evaluate=evaluate, close=lambda: closed.append("metric"))

    monkeypatch.setattr(cli, "build_visual_generator", build)
    monkeypatch.setattr(cli, "build_video_evaluator", metric)
    # Capture the actual temporary root even if generation fails before saving.
    original = cli.TemporaryDirectory

    def temporary(**kwargs):
        directory = original(dir=tmp_path, **kwargs)
        artifacts.append(Path(directory.name))
        return directory

    monkeypatch.setattr(cli, "TemporaryDirectory", temporary)
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--reference-config",
            str(reference),
            "--prompts",
            str(prompts),
            "--output-dir",
            str(tmp_path / "out"),
        ]
        + (["--artifacts-dir", str(tmp_path / "retained")] if retain else []),
        obj={"model": "model"},
    )
    assert result.exit_code == 1
    if failure.endswith("_build"):
        assert str(result.exception) == "build failed"
    else:
        assert (
            "Reference prompt index 0" if failure == "reference" else "Prompt index 0"
        ) in result.output
    assert not (output / "results.json").exists()
    if (output / "results.jsonl").exists():
        assert "stale" not in (output / "results.jsonl").read_text()
    expected_closed = {
        "reference_build": ["metric"],
        "target_build": ["reference", "metric"],
        "reference": ["reference", "metric"],
        "target": ["reference", "target", "metric"],
        "score": ["reference", "target", "metric"],
    }
    assert closed == expected_closed[failure]
    assert artifacts and all(path.exists() == retain for path in artifacts)
    if retain:
        assert str(artifacts[0]) in result.output


@pytest.mark.parametrize("key", ["reference_dir", "generated_dir"])
def test_reference_generation_rejects_conflicting_directories(tmp_path, monkeypatch, key):
    reference = tmp_path / "reference.yaml"
    reference.write_text("{}")
    options = tmp_path / "options.yaml"
    options.write_text(f"{key}: /unused\n")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox")
    monkeypatch.setattr(
        cli, "build_visual_generator", lambda *args: pytest.fail("must validate first")
    )
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--reference-config",
            str(reference),
            "--evaluator-options",
            str(options),
            "--prompts",
            str(prompts),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        obj={"model": "model"},
    )
    assert result.exit_code == 2
    assert "cannot be combined" in result.output


@pytest.mark.parametrize(
    "evaluator,options,message",
    [
        ("lpips", "net: invalid", "net must be alex, vgg, or squeeze"),
        ("lpips", "device: ''", "device must be a non-empty torch device string"),
        ("rmse", "net: alex", "Unknown RMSE options: ['net']"),
    ],
)
def test_reference_options_validated_before_generation(
    tmp_path, monkeypatch, evaluator, options, message
):
    reference = tmp_path / "reference.yaml"
    reference.write_text("{}")
    metric_options = tmp_path / "options.yaml"
    metric_options.write_text(options)
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox")
    monkeypatch.setattr(
        cli, "build_visual_generator", lambda *args: pytest.fail("must validate first")
    )
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--reference-config",
            str(reference),
            "--evaluator",
            evaluator,
            "--evaluator-options",
            str(metric_options),
            "--prompts",
            str(prompts),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        obj={"model": "model"},
    )
    assert result.exit_code == 2
    assert message in result.output


def test_latent_rmse_promotes_before_squaring(tmp_path):
    import math

    import torch

    from tensorrt_llm.evaluate.visual_gen.rmse import score_latent_files

    reference, candidate = tmp_path / "ref.safetensors", tmp_path / "test.safetensors"
    _save_latent_fixture({"video_latent": torch.zeros(1)}, str(reference))
    _save_latent_fixture(
        {"video_latent": torch.full((1,), 1e20, dtype=torch.float32)}, str(candidate)
    )
    score = score_latent_files(candidate, reference)["video_latent_rmse"]
    assert math.isfinite(score)
    assert score == pytest.approx(1e20)


@pytest.mark.parametrize("first_has_audio", [False, True])
def test_cli_rejects_cross_prompt_modality_changes(tmp_path, first_has_audio):
    import torch

    baseline, target = tmp_path / "baseline", tmp_path / "target"
    baseline.mkdir()
    target.mkdir()
    for index, has_audio in enumerate((first_has_audio, not first_has_audio)):
        tensors = {"video_latent": torch.ones(2)}
        if has_audio:
            tensors["audio_latent"] = torch.ones(2)
        for directory in (baseline, target):
            _save_latent_fixture(tensors, str(directory / f"{index:04d}.safetensors"))
    prompts = tmp_path / "prompts.json"
    prompts.write_text(
        json.dumps([{"id": "first", "prompt": "A fox"}, {"id": "second", "prompt": "A cat"}])
    )
    options = tmp_path / "rmse.yaml"
    options.write_text("reference_dir: baseline\ngenerated_dir: target\n")
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--evaluator",
            "rmse",
            "--evaluator-options",
            str(options),
            "--prompts",
            str(prompts),
            "--output-dir",
            str(output),
        ],
    )
    assert result.exit_code == 1
    assert "Prompt index 1 (id='second')" in result.output
    assert "Scored modalities must match" in result.output
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert [row["id"] for row in rows] == ["first"]
    assert not (output / "results.json").exists()


@pytest.mark.parametrize("launcher", ["torchrun", "srun"])
@pytest.mark.parametrize("rank", [0, 1])
def test_reference_generation_rejects_external_workers_before_loading(
    tmp_path, monkeypatch, launcher, rank
):
    for key in ("RANK", "WORLD_SIZE", "SLURM_PROCID", "SLURM_NTASKS"):
        monkeypatch.delenv(key, raising=False)
    rank_key, size_key = (
        ("RANK", "WORLD_SIZE") if launcher == "torchrun" else ("SLURM_PROCID", "SLURM_NTASKS")
    )
    monkeypatch.setenv(rank_key, str(rank))
    monkeypatch.setenv(size_key, "2")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")

    def fail(*args, **kwargs):
        raise AssertionError("Must reject before loading either model")

    monkeypatch.setattr(cli, "build_visual_generator", fail)
    reference, prompts = tmp_path / "reference.yaml", tmp_path / "prompts.txt"
    reference.write_text("{}")
    prompts.write_text("A fox")
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--reference-config",
            str(reference),
            "--prompts",
            str(prompts),
            "--output-dir",
            str(tmp_path / "reports"),
            "--artifacts-dir",
            str(tmp_path / "media"),
        ],
        obj={"model": "MiniMax-H3"},
    )
    assert result.exit_code == 2
    assert "external multi-rank torchrun/srun" in result.output
    assert "reference_dir" in result.output
    assert not (tmp_path / "media").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"height": "64", "width": "32"},
        {"num_frames": "141"},
        {"fps": "30"},
    ],
)
def test_latent_rmse_rejects_metadata_mismatch_with_same_tensor_shape(tmp_path, changes):
    import torch
    from safetensors.torch import save_file

    from tensorrt_llm.evaluate.visual_gen.rmse import score_latent_files

    reference, candidate = tmp_path / "ref.safetensors", tmp_path / "test.safetensors"
    tensors = {"video_latent": torch.ones(1, 16, 8)}
    _save_latent_fixture(tensors, str(reference))
    save_file(tensors, str(candidate), metadata={**_LATENT_METADATA, **changes})
    with pytest.raises(ValueError, match="Latent metadata mismatch"):
        score_latent_files(candidate, reference)


@pytest.mark.parametrize("metadata", [None, {}, {**_LATENT_METADATA, "fps": "nan"}])
def test_latent_rmse_rejects_missing_or_invalid_metadata(tmp_path, metadata):
    import torch
    from safetensors.torch import save_file

    from tensorrt_llm.evaluate.visual_gen.rmse import score_latent_files

    reference, candidate = tmp_path / "ref.safetensors", tmp_path / "test.safetensors"
    tensors = {"video_latent": torch.ones(2)}
    _save_latent_fixture(tensors, str(reference))
    save_file(tensors, str(candidate), metadata=metadata)
    with pytest.raises(ValueError, match="latent metadata"):
        score_latent_files(candidate, reference)


def test_save_latents_records_generation_metadata(tmp_path):
    import torch
    from safetensors import safe_open

    from tensorrt_llm.evaluate.visual_gen.rmse import save_latents
    from tensorrt_llm.visual_gen import VisualGenParams

    params = VisualGenParams(height=32, width=64, num_frames=124, frame_rate=24)
    path = tmp_path / "video.safetensors"
    save_latents(SimpleNamespace(video=torch.ones(2), audio=None), path, params)
    with safe_open(str(path), framework="pt") as file:
        assert file.metadata() == {**_LATENT_METADATA, "fps": str(params.frame_rate)}


@pytest.mark.parametrize(
    "side,dimensions",
    [
        ("target", {}),
        ("target", {"height": 32}),
        ("reference", {"width": 64}),
        ("reference", {"height": None, "width": None}),
        ("target", {"height": 0, "width": 64}),
        ("reference", {"height": 32, "width": -1}),
    ],
)
def test_rmse_requires_dimensions_before_either_generation(tmp_path, monkeypatch, side, dimensions):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox")
    configs = {}
    for name in ("target", "reference"):
        config = tmp_path / f"{name}.yaml"
        config.write_text(
            json.dumps(
                {"generation_params": dimensions if name == side else {"height": 32, "width": 64}}
            )
        )
        configs[name] = config
    monkeypatch.setattr(
        cli,
        "build_visual_generator",
        lambda *args: pytest.fail("must validate before loading models"),
    )
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--config",
            str(configs["target"]),
            "--reference-config",
            str(configs["reference"]),
            "--evaluator",
            "rmse",
            "--prompts",
            str(prompts),
            "--output-dir",
            str(tmp_path / "reports"),
        ],
        obj={"model": "MiniMax-H3"},
    )
    assert result.exit_code == 2, result.output
    assert (
        "RMSE generation requires an explicit positive integer generation_params." in result.output
    )
    option = "--config" if side == "target" else "--reference-config"
    assert f"Invalid value for {option}:" in result.output


@pytest.mark.parametrize("side", ["target", "reference"])
def test_reference_generation_validates_both_configs_before_loading(tmp_path, monkeypatch, side):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox")
    paths = {}
    for name in ("target", "reference"):
        paths[name] = tmp_path / f"{name}.yaml"
        paths[name].write_text("generation_params: {seeed: 1}" if name == side else "{}")
    monkeypatch.setattr(cli, "build_visual_generator", lambda *args: pytest.fail("loaded model"))
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--config",
            str(paths["target"]),
            "--reference-config",
            str(paths["reference"]),
            "--prompts",
            str(prompts),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        obj={"model": "model"},
    )
    assert result.exit_code == 2
    assert "Unknown VisualGenParams fields: ['seeed']" in result.output
    option = "--config" if side == "target" else "--reference-config"
    assert f"Invalid value for {option}:" in result.output


def test_reference_metric_load_failure_precedes_generation(tmp_path, monkeypatch):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox")
    reference = tmp_path / "reference.yaml"
    reference.write_text("{}")

    def fail_metric(*args):
        raise ModuleNotFoundError("lpips missing")

    monkeypatch.setattr(evaluators, "LPIPSVideoEvaluator", fail_metric)
    monkeypatch.setattr(cli, "build_visual_generator", lambda *args: pytest.fail("loaded model"))
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--reference-config",
            str(reference),
            "--prompts",
            str(prompts),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        obj={"model": "model"},
    )
    assert isinstance(result.exception, ModuleNotFoundError)
    assert str(result.exception) == "lpips missing"


def test_reference_empty_model_falls_back_to_root(tmp_path, monkeypatch):
    from tensorrt_llm.visual_gen import VisualGenParams

    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox")
    reference = tmp_path / "reference.yaml"
    reference.write_text("model: null")
    models = []

    def build(model, config):
        models.append(model)
        return SimpleNamespace(
            generate=lambda **kwargs: [
                SimpleNamespace(
                    error=None, video=True, save=lambda path: path.write_bytes(b"media")
                )
            ],
            close=lambda: None,
        ), VisualGenParams()

    monkeypatch.setattr(cli, "build_visual_generator", build)
    monkeypatch.setattr(
        cli,
        "build_video_evaluator",
        lambda *args, **kwargs: SimpleNamespace(
            evaluate=lambda *args: {"lpips": 0.0},
            close=lambda: None,
        ),
    )
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--reference-config",
            str(reference),
            "--prompts",
            str(prompts),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        obj={"model": "root-model"},
    )
    assert result.exit_code == 0, result.output
    assert models == ["root-model", "root-model"]


def test_video_eval_requires_reference_source(tmp_path):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox")
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        ["--prompts", str(prompts), "--output-dir", str(tmp_path / "out")],
        obj={"model": "model"},
    )
    assert result.exit_code == 2
    assert "Specify --evaluator-options or --reference-config." in result.output


def test_generator_applies_normalized_overrides_and_preserves_defaults(monkeypatch):
    from tensorrt_llm.evaluate.visual_gen import generators
    from tensorrt_llm.visual_gen import VisualGenParams

    defaults = VisualGenParams(height=128, width=256, num_inference_steps=7)
    backend = SimpleNamespace(default_params=defaults, close=lambda: None)
    monkeypatch.setattr(generators, "VisualGenGeneratorBackend", lambda **kwargs: backend)
    _, params = generators.build_visual_generator(
        "model", {"generation_params": {"height": "512", "seed": "17"}}
    )
    assert params.height == 512 and isinstance(params.height, int)
    assert params.seed == 17 and isinstance(params.seed, int)
    assert params.width == 256 and params.num_inference_steps == 7


@pytest.mark.parametrize("world_size", ["2", "invalid"])
def test_reference_generation_reports_invalid_launcher(tmp_path, monkeypatch, world_size):
    for key in ("SLURM_PROCID", "SLURM_NTASKS", "MASTER_ADDR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", world_size)
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("A fox")
    reference = tmp_path / "reference.yaml"
    reference.write_text("{}")
    monkeypatch.setattr(cli, "build_visual_generator", lambda *args: pytest.fail("loaded model"))
    result = CliRunner().invoke(
        cli.VideoGenerationEval.command,
        [
            "--reference-config",
            str(reference),
            "--prompts",
            str(prompts),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        obj={"model": "model"},
    )
    assert result.exit_code == 2, result.output
    assert "Invalid external launcher configuration" in result.output
    assert ("MASTER_ADDR" if world_size == "2" else "invalid") in result.output
