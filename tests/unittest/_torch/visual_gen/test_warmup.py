# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for VisualGen warmup configuration, plan resolution, and shape validation."""

import contextlib
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from pydantic import ValidationError

import tensorrt_llm._torch.visual_gen.cuda_graph_runner as graph_runner_module
import tensorrt_llm._torch.visual_gen.pipeline as pipeline_module
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunner, CUDAGraphRunnerConfig
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.visual_gen.args import CompilationConfig, VisualGenArgs


def test_graph_capture_warmups_discard_outputs(monkeypatch):
    discarded = []

    @contextlib.contextmanager
    def discard(inputs):
        discarded.append(inputs)
        yield

    monkeypatch.setattr(graph_runner_module, "discard_nccl_window_tensor_outputs", discard)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "CUDAGraph", MagicMock)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "graph_pool_handle", lambda: (1, 2))
    monkeypatch.setattr(
        graph_runner_module, "nccl_window_graph_capture", lambda *args: contextlib.nullcontext()
    )
    monkeypatch.setattr(graph_runner_module.gc, "collect", lambda: None)

    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    runner.capture((), lambda marker: marker, (1,), {})

    assert len(discarded) == runner.WARMUP_STEPS


def test_cleanup_releases_distinct_nccl_window_graph_owners_after_graph_reset(monkeypatch):
    class FakeCUDAGraph:
        def __init__(self):
            self.was_reset = False

        def reset(self):
            self.was_reset = True

    first_pool = (1, 2)
    second_pool = (3, 4)
    graphs = [FakeCUDAGraph(), FakeCUDAGraph(), FakeCUDAGraph()]
    runners = {}
    for name, graph, pool in (
        ("first", graphs[0], first_pool),
        ("second", graphs[1], first_pool),
        ("third", graphs[2], second_pool),
    ):
        runner = CUDAGraphRunner(
            CUDAGraphRunnerConfig(use_cuda_graph=True, cuda_graph_mem_pool=pool)
        )
        runner.graphs = {"decode": graph}
        runners[name] = runner

    pipeline = object.__new__(BasePipeline)
    pipeline._profiler = MagicMock()
    pipeline.offloader = MagicMock()
    pipeline._cuda_graph_runners = runners
    released_pools = []

    def release_graph_pool(graph_pool):
        assert all(graph.was_reset for graph in graphs)
        assert all(not runner.graphs for runner in runners.values())
        released_pools.append(graph_pool)

    monkeypatch.setattr(
        pipeline_module,
        "release_nccl_window_graph_owner",
        release_graph_pool,
    )

    pipeline.cleanup()

    pipeline._profiler.close_window.assert_called_once_with()
    assert set(released_pools) == {first_pool, second_pool}
    assert len(released_pools) == 2
    assert all(runner.memory_pool is None for runner in runners.values())


def test_request_scopes_nccl_window_outputs(monkeypatch):
    events = []
    anchor = object()
    output = object()

    class Scope:
        def __enter__(self):
            events.append(("begin", anchor))
            return self

        def escape(self, value):
            events.append(("escape", value))
            return value

        def __exit__(self, *args):
            events.append(("end",))

    pipeline = object.__new__(BasePipeline)
    pipeline._is_warmup = True
    pipeline._profiler = MagicMock()
    pipeline._nccl_window_tensor_scope_anchor = lambda: anchor
    pipeline.infer = lambda req: output
    monkeypatch.setattr(pipeline_module, "nccl_window_tensor_scope", lambda value: Scope())

    assert pipeline.run_inference(object()) is output
    assert events == [("begin", anchor), ("escape", output), ("end",)]


def test_transformer_blocks_receive_nccl_window_scopes(monkeypatch):
    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    handles = [MagicMock(), MagicMock()]
    captured = []

    def install(modules):
        captured.extend(modules)
        return handles

    pipeline = object.__new__(BasePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = MagicMock(allreduce_strategy=AllReduceStrategy.NCCL)
    pipeline.mapping = MagicMock(tp_size=2)
    pipeline.transformer = Transformer()
    pipeline._nccl_window_tensor_scope_hooks = []
    monkeypatch.setattr(
        type(pipeline), "transformer_components", property(lambda self: ["transformer"])
    )
    monkeypatch.setattr(pipeline_module, "install_module_nccl_window_tensor_scopes", install)

    pipeline._install_nccl_window_tensor_scope_hooks()
    assert captured == list(pipeline.transformer.blocks)
    assert pipeline._nccl_window_tensor_scope_hooks == handles

    pipeline._remove_nccl_window_tensor_scope_hooks()
    for handle in handles:
        handle.remove.assert_called_once_with()


def test_warmup_pass_discards_nccl_window_outputs(monkeypatch):
    events = []
    anchor = object()

    @contextlib.contextmanager
    def discard(value):
        events.append(("begin", value))
        yield
        events.append(("end",))

    pipeline = object.__new__(BasePipeline)
    pipeline._nccl_window_tensor_scope_anchor = lambda: anchor
    pipeline._run_warmup = lambda *args: events.append(("warmup", args))
    monkeypatch.setattr(pipeline_module, "discard_nccl_window_tensor_outputs", discard)
    monkeypatch.setattr(pipeline_module.torch.cuda, "synchronize", lambda: None)

    pipeline._run_warmup_pass([(16, 32, 1)], 2)

    assert events == [
        ("begin", anchor),
        ("warmup", (16, 32, 1, 2)),
        ("end",),
    ]


class TestCompilationConfig:
    """CompilationConfig construction and validation."""

    def test_default_values(self):
        cfg = CompilationConfig()
        assert cfg.resolutions is None
        assert cfg.num_frames is None

    def test_explicit_values(self):
        cfg = CompilationConfig(
            resolutions=[(480, 832), (720, 1280)],
            num_frames=[33, 81],
        )
        assert len(cfg.resolutions) == 2
        assert cfg.num_frames == [33, 81]

    def test_empty_lists(self):
        cfg = CompilationConfig(resolutions=[], num_frames=[])
        assert cfg.resolutions == []
        assert cfg.num_frames == []

    def test_partial_resolutions_only(self):
        cfg = CompilationConfig(resolutions=[(1920, 1080)])
        assert cfg.resolutions == [(1920, 1080)]
        assert cfg.num_frames is None

    def test_partial_num_frames_only(self):
        cfg = CompilationConfig(num_frames=[81])
        assert cfg.resolutions is None
        assert cfg.num_frames == [81]

    def test_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            CompilationConfig(resolutions=[(480, 832)], bad_field=True)


class TestVisualGenArgsWarmup:
    """CompilationConfig integration with VisualGenArgs."""

    def test_default_warmup(self):
        args = VisualGenArgs(model="/tmp/model")
        assert isinstance(args.compilation_config, CompilationConfig)
        assert args.compilation_config.resolutions is None
        assert args.compilation_config.num_frames is None

    def test_warmup_from_dict(self):
        args = VisualGenArgs(
            model="/tmp/model",
            compilation_config={"resolutions": [(480, 832)], "num_frames": [33, 81]},
        )
        assert args.compilation_config.resolutions == [(480, 832)]
        assert args.compilation_config.num_frames == [33, 81]

    def test_warmup_from_yaml(self, tmp_path):
        yaml_path = tmp_path / "config.yml"
        yaml_path.write_text(
            "model: /tmp/model\n"
            "compilation_config:\n"
            "  resolutions:\n"
            "    - [480, 832]\n"
            "    - [720, 1280]\n"
            "  num_frames: [33, 81]\n"
        )
        args = VisualGenArgs.from_yaml(yaml_path)
        assert len(args.compilation_config.resolutions) == 2
        assert args.compilation_config.num_frames == [33, 81]

    def test_warmup_pickle_roundtrip(self):
        import pickle

        args = VisualGenArgs(
            model="/tmp/model",
            compilation_config=CompilationConfig(resolutions=[(480, 832)], num_frames=[33]),
        )
        restored = pickle.loads(pickle.dumps(args))
        assert restored.compilation_config.resolutions == [(480, 832)]
        assert restored.compilation_config.num_frames == [33]


# ---------------------------------------------------------------------------
# Stub pipelines for testing resolve_warmup_plan() and validate_resolution()
# without loading a real model.
# ---------------------------------------------------------------------------


class _BaseStubPipeline(BasePipeline):
    """Minimal stub that skips real __init__ (no DiffusionModelConfig needed)."""

    def __init__(self, warmup_cfg):
        torch.nn.Module.__init__(self)
        self._warmed_up_shapes = set()
        self.transformer = None
        self.pipeline_config = MagicMock()
        self.pipeline_config.compilation = warmup_cfg or CompilationConfig()
        # warmup() branches on this; keep the stub on the plain (no-autotune) path.
        self.pipeline_config.torch_compile.enable_autotune = False

    def forward(self, *args, **kwargs):
        pass

    def _init_transformer(self):
        pass

    def infer(self, req):
        pass

    def _run_warmup(self, height, width, num_frames, steps):
        pass


def _make_stub_pipeline(warmup_cfg=None):
    """Wan-like stub: resolution must be multiple of 16, (num_frames-1) % 4 == 0."""

    class WanStub(_BaseStubPipeline):
        @property
        def default_warmup_resolutions(self):
            return [(480, 832), (720, 1280)]

        @property
        def default_warmup_num_frames(self):
            return [33, 81]

        @property
        def resolution_multiple_of(self):
            return (16, 16)

    return WanStub(warmup_cfg)


def _make_flux_stub_pipeline(warmup_cfg=None):
    """Flux-like stub: image only, num_frames must be 1."""

    class FluxStub(_BaseStubPipeline):
        @property
        def default_warmup_resolutions(self):
            return [(1024, 1024)]

        @property
        def default_warmup_num_frames(self):
            return [1]

    return FluxStub(warmup_cfg)


class TestResolveWarmupPlan:
    """resolve_warmup_plan() Cartesian product and priority logic."""

    def test_default_no_user_config(self):
        """No user config → model defaults → Cartesian product."""
        pipe = _make_stub_pipeline()
        shapes, steps = pipe.resolve_warmup_plan()
        assert steps == 2
        assert len(shapes) == 4  # 2 resolutions x 2 frame counts
        assert (480, 832, 33) in shapes
        assert (480, 832, 81) in shapes
        assert (720, 1280, 33) in shapes
        assert (720, 1280, 81) in shapes

    def test_user_resolutions_only(self):
        """User specifies resolutions, num_frames from model default."""
        cfg = CompilationConfig(resolutions=[(1920, 1088)])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert len(shapes) == 2  # 1 resolution x 2 default frame counts
        assert (1920, 1088, 33) in shapes
        assert (1920, 1088, 81) in shapes

    def test_user_num_frames_only(self):
        """User specifies num_frames, resolutions from model default."""
        cfg = CompilationConfig(num_frames=[81])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert len(shapes) == 2  # 2 default resolutions x 1 frame count
        assert (480, 832, 81) in shapes
        assert (720, 1280, 81) in shapes

    def test_user_both(self):
        """User specifies both → user values Cartesian product."""
        cfg = CompilationConfig(
            resolutions=[(256, 256)],
            num_frames=[5],
        )
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert shapes == [(256, 256, 5)]

    def test_empty_resolutions_skips_warmup(self):
        """Empty resolutions → no shapes → warmup skipped."""
        cfg = CompilationConfig(resolutions=[], num_frames=[33])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert shapes == []

    def test_empty_num_frames_skips_warmup(self):
        """Empty num_frames → no shapes → warmup skipped."""
        cfg = CompilationConfig(resolutions=[(480, 832)], num_frames=[])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert shapes == []

    def test_invalid_user_resolution_skipped(self):
        """User resolution not multiple of 16 → warning, shape skipped."""
        cfg = CompilationConfig(resolutions=[(481, 832)])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert (481, 832, 33) not in shapes
        assert (481, 832, 81) not in shapes

    def test_any_user_num_frames_accepted(self):
        """Any num_frames accepted in warmup (rounded in forward)."""
        cfg = CompilationConfig(num_frames=[30])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert len(shapes) == 2  # 2 resolutions x 1 frame count

    def test_flux_default(self):
        """Flux default: 1 resolution x 1 frame = 1 shape."""
        pipe = _make_flux_stub_pipeline()
        shapes, steps = pipe.resolve_warmup_plan()
        assert shapes == [(1024, 1024, 1)]
        assert steps == 2

    def test_flux_any_num_frames_accepted(self):
        """Flux: any num_frames accepted in warmup (no frame validation)."""
        cfg = CompilationConfig(num_frames=[81])
        pipe = _make_flux_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert len(shapes) == 1  # 1 resolution x 1 frame count


class TestValidateShape:
    """validate_resolution() model constraint checks."""

    def test_valid_wan_shape(self):
        pipe = _make_stub_pipeline()
        pipe.validate_resolution(480, 832, 33)
        pipe.validate_resolution(720, 1280, 81)

    def test_invalid_resolution_height(self):
        pipe = _make_stub_pipeline()
        with pytest.raises(ValueError, match="must be multiples of"):
            pipe.validate_resolution(481, 832, 33)

    def test_invalid_resolution_width(self):
        pipe = _make_stub_pipeline()
        with pytest.raises(ValueError, match="must be multiples of"):
            pipe.validate_resolution(480, 833, 33)

    def test_any_frame_count_accepted(self):
        """validate_resolution does not check frame counts (silently rounded in forward)."""
        pipe = _make_stub_pipeline()
        pipe.validate_resolution(480, 832, 30)
        pipe.validate_resolution(480, 832, 1)
        pipe.validate_resolution(480, 832, 8)


class TestWarmupExecution:
    """warmup() integration: shapes recorded in _warmed_up_shapes."""

    def test_warmup_records_shapes(self):
        pipe = _make_stub_pipeline()
        pipe.warmup()
        assert len(pipe._warmed_up_shapes) == 4
        assert (480, 832, 33) in pipe._warmed_up_shapes
        assert (720, 1280, 81) in pipe._warmed_up_shapes

    def test_warmup_empty_shapes_skips(self):
        cfg = CompilationConfig(resolutions=[], num_frames=[])
        pipe = _make_stub_pipeline(cfg)
        pipe.warmup()
        assert pipe._warmed_up_shapes == set()

    def test_warmup_user_shapes_recorded(self):
        cfg = CompilationConfig(resolutions=[(480, 832)], num_frames=[33])
        pipe = _make_stub_pipeline(cfg)
        pipe.warmup()
        assert pipe._warmed_up_shapes == {(480, 832, 33)}


class TestWarmupPhasing:
    """warmup() tune/merge/capture phasing: number of warmup passes per config.

    Fully mocked (autotune, communicator, dist, the pass itself) so it exercises
    the branch logic without a GPU or a real process group.
    """

    def _count_passes(self, monkeypatch, *, enable_autotune, world_size, cuda_graph_enable):
        import tensorrt_llm._torch.visual_gen.pipeline as pmod

        pipe = _make_stub_pipeline(CompilationConfig(resolutions=[(480, 832)], num_frames=[33]))
        pipe.pipeline_config.torch_compile.enable_autotune = enable_autotune
        pipe.pipeline_config.cuda_graph.enable = cuda_graph_enable

        passes = {"n": 0}
        monkeypatch.setattr(
            pipe, "_run_warmup_pass", lambda shapes, steps: passes.__setitem__("n", passes["n"] + 1)
        )
        monkeypatch.setattr(pipe, "disallow_cuda_graph_capture", lambda: contextlib.nullcontext())
        monkeypatch.setattr(pmod, "autotune", lambda **kw: contextlib.nullcontext())
        monkeypatch.setattr(pmod, "_VisualGenAutotuneDist", lambda amap: object())
        monkeypatch.setattr(pmod.dist, "is_initialized", lambda: world_size > 1)
        monkeypatch.setattr(pmod.dist, "get_world_size", lambda: world_size)

        pipe.warmup()
        return passes["n"]

    def test_no_autotune_one_pass(self, monkeypatch):
        assert (
            self._count_passes(
                monkeypatch, enable_autotune=False, world_size=1, cuda_graph_enable=True
            )
            == 1
        )

    def test_single_rank_one_pass(self, monkeypatch):
        assert (
            self._count_passes(
                monkeypatch, enable_autotune=True, world_size=1, cuda_graph_enable=True
            )
            == 1
        )

    def test_multi_rank_two_pass(self, monkeypatch):
        assert (
            self._count_passes(
                monkeypatch, enable_autotune=True, world_size=2, cuda_graph_enable=True
            )
            == 2
        )

    def test_multi_rank_graph_off_one_pass(self, monkeypatch):
        assert (
            self._count_passes(
                monkeypatch, enable_autotune=True, world_size=2, cuda_graph_enable=False
            )
            == 1
        )

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("cuda_graph_enable", [False, True])
    @pytest.mark.parametrize("needs_eager_warmup", [False, True])
    @pytest.mark.parametrize("autotune_mode", ["off", "local", "merge"])
    def test_eager_warmup_order(
        self,
        monkeypatch: pytest.MonkeyPatch,
        cuda_graph_enable: bool,
        needs_eager_warmup: bool,
        autotune_mode: str,
    ) -> None:
        events = []
        pipe = _make_stub_pipeline(
            CompilationConfig(resolutions=[(480, 832), (720, 1280)], num_frames=[33])
        )
        pipe.pipeline_config.torch_compile.enable_autotune = autotune_mode != "off"
        pipe.pipeline_config.cuda_graph.enable = cuda_graph_enable
        pipe.transformer = SimpleNamespace(
            sharder=SimpleNamespace(
                needs_eager_warmup=needs_eager_warmup, close=lambda: events.append("close")
            )
        )
        runner = SimpleNamespace(allow_capture=True)
        pipe._cuda_graph_runners = {"transformer": runner}
        shapes, steps = pipe.resolve_warmup_plan()

        def run_pass(actual_shapes: list[tuple[int, int, int]], actual_steps: int) -> None:
            assert actual_shapes == shapes and actual_steps == steps
            assert pipe._is_warmup
            events.append(
                "capture_pass" if cuda_graph_enable and runner.allow_capture else "eager_pass"
            )

        @contextlib.contextmanager
        def disallow_capture() -> Iterator[None]:
            events.append("capture_off")
            with BasePipeline.disallow_cuda_graph_capture(pipe):
                yield
            events.append("capture_restored")

        merge = object()

        @contextlib.contextmanager
        def autotune(**kwargs: object) -> Iterator[None]:
            assert kwargs.get("post_tune_merge_dist") is (
                merge if autotune_mode == "merge" else None
            )
            events.append("tune_enter")
            yield
            events.append("merge" if autotune_mode == "merge" else "tune_exit")

        monkeypatch.setattr(pipe, "_run_warmup_pass", run_pass)
        monkeypatch.setattr(pipe, "disallow_cuda_graph_capture", disallow_capture)
        monkeypatch.setattr(pipeline_module, "autotune", autotune)
        monkeypatch.setattr(pipeline_module, "_VisualGenAutotuneDist", lambda amap: merge)
        monkeypatch.setattr(
            pipeline_module.dist, "is_initialized", lambda: autotune_mode == "merge"
        )
        monkeypatch.setattr(pipeline_module.dist, "get_world_size", lambda: 2)

        pipe.warmup()

        regular_pass = "capture_pass" if cuda_graph_enable else "eager_pass"
        if autotune_mode == "merge":
            expected = ["capture_off", "tune_enter", "eager_pass", "merge", "capture_restored"]
            if cuda_graph_enable:
                expected.append("capture_pass")
        else:
            expected = (
                ["capture_off", "eager_pass", "capture_restored"]
                if cuda_graph_enable and needs_eager_warmup
                else []
            )
            expected += (
                ["tune_enter", regular_pass, "tune_exit"]
                if autotune_mode == "local"
                else [regular_pass]
            )
        assert events == expected
        assert runner.allow_capture and not pipe._is_warmup
        assert pipe._warmed_up_shapes == set(shapes)

    @pytest.mark.cpu_only
    def test_cleanup_clears_graphs_before_sharder_close(self) -> None:
        events = []
        pipe = _make_stub_pipeline()
        pipe._profiler = MagicMock()
        pipe.offloader = MagicMock()
        runners = {}
        for name in ("first", "second"):
            runner = MagicMock()
            runner._get_pool.return_value = None
            runner.clear.side_effect = lambda name=name: events.append(f"clear_{name}")
            runners[name] = runner
        pipe._cuda_graph_runners = runners

        def close() -> None:
            for runner in runners.values():
                runner.clear.assert_called_once_with()
            events.append("close")

        pipe.transformer = SimpleNamespace(
            sharder=SimpleNamespace(needs_eager_warmup=True, close=close)
        )
        pipe.cleanup()
        assert events == ["clear_first", "clear_second", "close"]


class TestRequestValidation:
    """Request-level validation: validate_resolution() + _warmed_up_shapes check."""

    def test_valid_warmed_shape_no_warning(self, caplog):
        """Request with a warmed-up shape → no warning."""
        pipe = _make_stub_pipeline()
        pipe.warmup()

        req = MagicMock()
        req.height, req.width, req.num_frames = 480, 832, 33

        pipe.validate_resolution(req.height, req.width, req.num_frames)
        shape = (req.height, req.width, req.num_frames)
        assert shape in pipe._warmed_up_shapes

    def test_valid_unwarmed_shape_warns(self):
        """Request with valid but un-warmed shape → pipeline accepts but would warn."""
        cfg = CompilationConfig(resolutions=[(480, 832)], num_frames=[33])
        pipe = _make_stub_pipeline(cfg)
        pipe.warmup()

        pipe.validate_resolution(720, 1280, 81)
        assert (720, 1280, 81) not in pipe._warmed_up_shapes

    def test_invalid_shape_raises_before_warmup_check(self):
        """Invalid shape → raises ValueError, never reaches warmup check."""
        pipe = _make_stub_pipeline()
        pipe.warmup()

        with pytest.raises(ValueError, match="must be multiples of"):
            pipe.validate_resolution(481, 832, 33)
