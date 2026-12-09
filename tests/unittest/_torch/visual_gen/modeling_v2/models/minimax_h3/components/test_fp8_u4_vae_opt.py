# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for MiniMax-H3 FP8 U4 Video/Audio VAE configuration (SM103 & SM107)."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import vae as vae_mod
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.tiled_vae import (
    TiledAutoencoderKLMiniMaxH3,
    _decoder_graph_max_shapes,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.vae_fp8_conversion import (
    prepare_fp8_decoder,
)

pytestmark = pytest.mark.cpu_only

VAE_PATH = (
    Path(__file__).resolve().parents[8]
    / "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/vae.py"
)
TILED_VAE_PATH = (
    Path(__file__).resolve().parents[8]
    / "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/tiled_vae.py"
)


def _load_vae_opt(capability: tuple[int, int]):
    tree = ast.parse(VAE_PATH.read_text())
    keep = {
        "_SUPPORTED_VAE_CAPABILITIES",
        "_DEFAULT_VAE_GRAPH_MAX_SHAPES",
        "_VAE_FP8_TILE",
        "_VAE_FP8_QTILE_U1",
        "_VAE_FP8_QTILE_U4",
        "_is_supported_fp8_vae_cuda",
        "configure_u4_video_vae_pre_load",
        "configure_u4_video_vae_post_load",
    }
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in keep:
            new_body = [stmt for stmt in node.body if not isinstance(stmt, ast.ImportFrom)]
            fn = ast.FunctionDef(
                name=node.name,
                args=node.args,
                body=new_body,
                decorator_list=node.decorator_list,
                returns=node.returns,
                type_comment=node.type_comment,
                type_params=getattr(node, "type_params", []),
            )
            ast.copy_location(fn, node)
            body.append(fn)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in keep for t in node.targets
        ):
            body.append(node)
    events = []
    ns = {
        "torch": SimpleNamespace(
            device=object,
            cuda=SimpleNamespace(get_device_capability=lambda dev: capability),
        ),
        "logger": SimpleNamespace(info=lambda msg: events.append(("log", msg))),
        "prepare_fp8_decoder": lambda dec, *, mlp_tile, q_tile: events.append(
            ("convert", dec, mlp_tile, q_tile)
        ),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(VAE_PATH), "exec"), ns)
    ns["_events"] = events
    return ns


class TestFp8U4VaeOptContracts(unittest.TestCase):
    def test_cpu_component_import_does_not_register_fp8_kernels(self):
        code = (
            "import sys\n"
            "from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components "
            "import vae\n"
            "assert 'tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels."
            "vae_decoder_fp8' not in sys.modules\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_load_helper_sets_tiles_before_installing_decoder_modules(self):
        decoder = object()
        events = []

        def convert(dec):
            events.append(("convert", dec))
            return 37

        kernel = SimpleNamespace(
            set_tiles=lambda **tiles: events.append(("tiles", tiles)),
            convert_decoder_linears_fp8=convert,
        )
        module = (
            "tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.vae_decoder_fp8"
        )
        with patch.dict(sys.modules, {module: kernel}):
            count = prepare_fp8_decoder(decoder, mlp_tile=(16, 1024, 8), q_tile=(64, 4, 8))
        self.assertEqual(count, 37)
        self.assertEqual(
            events,
            [("tiles", {"mlp": (16, 1024, 8), "q": (64, 4, 8)}), ("convert", decoder)],
        )

    def test_component_has_no_direct_fp8_kernel_import(self):
        tree = ast.parse(VAE_PATH.read_text())
        imports = [
            node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        for imp in imports:
            mod = getattr(imp, "module", "") or ""
            self.assertNotIn("vae_decoder_fp8", mod)

    def test_unsupported_arch_and_cpu_are_strict_noops(self):
        for cap, dev_type in (((9, 0), "cuda"), ((10, 7), "cpu")):
            ns = _load_vae_opt(cap)
            vae = SimpleNamespace(decoder="DEC", decoder_graph_max_shapes=0)
            dev = SimpleNamespace(type=dev_type)
            self.assertFalse(ns["configure_u4_video_vae_pre_load"](vae, dev))
            self.assertFalse(ns["configure_u4_video_vae_post_load"](vae, dev))
            self.assertEqual(vae.decoder_graph_max_shapes, 0)
            self.assertEqual(ns["_events"], [])

    def test_sm103_and_sm107_configure_chunk_graph_and_fp8_decoder(self):
        for cap in ((10, 3), (10, 7)):
            ns = _load_vae_opt(cap)
            decoder = SimpleNamespace()
            vae = SimpleNamespace(decoder=decoder, decoder_graph_max_shapes=0)
            dev = SimpleNamespace(type="cuda")
            self.assertTrue(ns["configure_u4_video_vae_pre_load"](vae, dev))
            self.assertEqual(vae.decoder_graph_max_shapes, 2)
            self.assertTrue(ns["configure_u4_video_vae_post_load"](vae, dev, ulysses_size=4))
            self.assertIn(("convert", decoder, (16, 1024, 8), (64, 4, 8)), ns["_events"])
            self.assertTrue(decoder._h3_fp8_prepared)

    def test_audio_decode_graph_guards_default_stream_nested_capture_and_max_shapes(self):
        tree = ast.parse(VAE_PATH.read_text())
        body = [
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "AudioDecodeGraph"
        ]
        state = {
            "stream": 0,
            "capturing": False,
            "grad": False,
            "autocast_enabled": False,
            "autocast_dtype": "FP16",
            "eager_calls": 0,
            "replays": 0,
        }

        class _FakeGraph:
            def replay(self):
                state["replays"] += 1

        class _FakeCtx:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class _FakeTensor:
            def __init__(self, shape):
                self.shape = shape
                self.dtype = "FP32"
                self.device = "cuda:0"
                self.is_cuda = True

            def clone(self):
                return _FakeTensor(self.shape)

            def copy_(self, other):
                return self

        ns = {
            "torch": SimpleNamespace(
                Tensor=object,
                is_grad_enabled=lambda: state["grad"],
                is_autocast_enabled=lambda dev: state["autocast_enabled"],
                get_autocast_dtype=lambda dev: state["autocast_dtype"],
                cuda=SimpleNamespace(
                    CUDAGraph=_FakeGraph,
                    graph=lambda g, stream=None: _FakeCtx(),
                    is_current_stream_capturing=lambda: state["capturing"],
                    current_stream=lambda dev: SimpleNamespace(cuda_stream=state["stream"]),
                ),
            )
        }
        exec(compile(ast.Module(body=body, type_ignores=[]), str(VAE_PATH), "exec"), ns)

        def eager(x, *, return_dict=True):
            state["eager_calls"] += 1
            return (x,)

        wrapper = ns["AudioDecodeGraph"](eager, max_shapes=3)
        wrapper(_FakeTensor((1, 8)), return_dict=False)
        self.assertEqual(len(wrapper._cache), 0)
        state["stream"] = 99
        state["capturing"] = True
        wrapper(_FakeTensor((1, 8)), return_dict=False)
        self.assertEqual(len(wrapper._cache), 0)
        state["capturing"] = False
        wrapper(_FakeTensor((1, 8)), return_dict=False)
        self.assertEqual(len(wrapper._cache), 1)
        self.assertEqual(state["replays"], 1)
        # Switching autocast state or dtype creates a separate cache key instead of reusing.
        state["autocast_enabled"] = True
        state["autocast_dtype"] = "FP16"
        wrapper(_FakeTensor((1, 8)), return_dict=False)
        self.assertEqual(len(wrapper._cache), 2)
        state["autocast_dtype"] = "BF16"
        wrapper(_FakeTensor((1, 8)), return_dict=False)
        self.assertEqual(len(wrapper._cache), 3)
        # Fourth distinct key exceeds max_shapes=3 and runs eagerly without capturing.
        wrapper(_FakeTensor((1, 16)), return_dict=False)
        self.assertEqual(len(wrapper._cache), 3)
        self.assertEqual(state["replays"], 3)

    def test_video_run_decoder_guards_capture_grad_and_autocast_dtype(self):
        tree = ast.parse(TILED_VAE_PATH.read_text())
        fn_max = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_decoder_graph_max_shapes"
        )
        cls_node = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "TiledAutoencoderKLMiniMaxH3"
        )
        run_node = next(
            n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "_run_decoder"
        )
        state = {
            "grad": False,
            "capturing": False,
            "autocast_enabled": True,
            "autocast_dtype": "FP16",
            "captures": 0,
            "replays": 0,
            "eager": 0,
        }

        class _FakeGraph:
            def replay(self):
                state["replays"] += 1

        class _FakeCtx:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class _FakeGraphCtx(_FakeCtx):
            def __enter__(self):
                state["captures"] += 1
                return self

        class _FakeDev:
            type = "cuda"

        dev = _FakeDev()

        class _FakeLatent:
            def __init__(self, shape):
                self.shape = shape
                self.dtype = "FP16"
                self.device = dev

            def contiguous(self):
                return self

            def clone(self):
                return _FakeLatent(self.shape)

            def copy_(self, other):
                return self

        ns = {
            "torch": SimpleNamespace(
                Tensor=object,
                float16="FP16",
                is_grad_enabled=lambda: state["grad"],
                is_autocast_enabled=lambda dev: state["autocast_enabled"],
                get_autocast_dtype=lambda dev: state["autocast_dtype"],
                autocast=lambda **kw: _FakeCtx(),
                cuda=SimpleNamespace(
                    is_current_stream_capturing=lambda: state["capturing"],
                    CUDAGraph=_FakeGraph,
                    synchronize=lambda dev: None,
                    graph=lambda g: _FakeGraphCtx(),
                ),
            ),
            "logger": SimpleNamespace(info=lambda msg: None),
        }
        exec(
            compile(
                ast.Module(body=[fn_max, run_node], type_ignores=[]),
                str(TILED_VAE_PATH),
                "exec",
            ),
            ns,
        )

        class _FakeVae:
            decoder_graph_max_shapes = 4

            def post_quant_conv(self, x):
                return x

            def decoder(self, x):
                state["eager"] += 1
                return x

        vae = _FakeVae()
        run_decoder = ns["_run_decoder"]
        x = _FakeLatent((2, 4, 2, 8, 8))

        # 1st call warms:
        run_decoder(vae, x)
        self.assertEqual(vae._vae_graphs[(x.shape, "FP16", x.device, True, "FP16")], "warm")
        self.assertEqual(state["captures"], 0)

        # Calling a warmed shape while outer stream is capturing or grad is enabled must bypass capture!
        state["capturing"] = True
        run_decoder(vae, x)
        self.assertEqual(state["captures"], 0)
        self.assertEqual(vae._vae_graphs[(x.shape, "FP16", x.device, True, "FP16")], "warm")
        state["capturing"] = False

        state["grad"] = True
        run_decoder(vae, x)
        self.assertEqual(state["captures"], 0)
        state["grad"] = False

        # 2nd normal call captures, 3rd replays:
        run_decoder(vae, x)
        self.assertEqual(state["captures"], 1)
        self.assertEqual(state["replays"], 1)
        run_decoder(vae, x)
        self.assertEqual(state["captures"], 1)
        self.assertEqual(state["replays"], 2)

        # Switching autocast dtype to BF16 does not reuse the FP16 graph:
        state["autocast_dtype"] = "BF16"
        run_decoder(vae, x)
        self.assertEqual(vae._vae_graphs[(x.shape, "FP16", x.device, True, "BF16")], "warm")
        self.assertEqual(state["replays"], 2)

    def test_tiled_vae_decoder_graph_max_shapes_defaults_to_zero(self):
        self.assertEqual(TiledAutoencoderKLMiniMaxH3.decoder_graph_max_shapes, 0)
        self.assertEqual(_decoder_graph_max_shapes(SimpleNamespace()), 0)
        self.assertEqual(_decoder_graph_max_shapes(SimpleNamespace(decoder_graph_max_shapes=2)), 2)

    def test_install_audio_vae_cuda_graph_is_idempotent_on_supported_device(self):
        orig_cap = torch.cuda.get_device_capability
        torch.cuda.get_device_capability = lambda dev: (10, 7)
        try:
            audio_vae = SimpleNamespace(decode=lambda x, *, return_dict=True: (x,))
            dev = SimpleNamespace(type="cuda")
            self.assertTrue(vae_mod.install_audio_vae_cuda_graph(audio_vae, dev))
            first = audio_vae.decode
            self.assertIsInstance(first, vae_mod.AudioDecodeGraph)
            self.assertTrue(vae_mod.install_audio_vae_cuda_graph(audio_vae, dev))
            self.assertIs(audio_vae.decode, first)
        finally:
            torch.cuda.get_device_capability = orig_cap


if __name__ == "__main__":
    unittest.main()
