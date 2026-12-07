# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for MiniMax-H3 FP8 U4 Video/Audio VAE configuration (SM103 & SM107)."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import vae as vae_mod
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.tiled_vae import (
    TiledAutoencoderKLMiniMaxH3,
    _decoder_graph_max_shapes,
)

pytestmark = pytest.mark.cpu_only

VAE_PATH = (
    Path(__file__).resolve().parents[8]
    / "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/vae.py"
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
        "set_tiles": lambda mlp, q: events.append(("set_tiles", mlp, q)),
        "convert_decoder_linears_fp8": lambda dec: events.append(("convert", dec)),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(VAE_PATH), "exec"), ns)
    ns["_events"] = events
    return ns


class TestFp8U4VaeOptContracts(unittest.TestCase):
    def test_module_does_not_eagerly_import_fp8_kernels_at_top_level(self):
        tree = ast.parse(VAE_PATH.read_text())
        top_imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
        for imp in top_imports:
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
            vae = SimpleNamespace(decoder="DEC", decoder_graph_max_shapes=0)
            dev = SimpleNamespace(type="cuda")
            self.assertTrue(ns["configure_u4_video_vae_pre_load"](vae, dev))
            self.assertEqual(vae.decoder_graph_max_shapes, 2)
            self.assertTrue(ns["configure_u4_video_vae_post_load"](vae, dev, ulysses_size=4))
            self.assertIn(("set_tiles", (16, 1024, 8), (64, 4, 8)), ns["_events"])
            self.assertIn(("convert", "DEC"), ns["_events"])

    def test_audio_decode_graph_guards_default_stream_nested_capture_and_max_shapes(self):
        tree = ast.parse(VAE_PATH.read_text())
        body = [
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "AudioDecodeGraph"
        ]
        state = {"stream": 0, "capturing": False, "eager_calls": 0, "replays": 0}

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
                is_grad_enabled=lambda: False,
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

        wrapper = ns["AudioDecodeGraph"](eager, max_shapes=2)
        wrapper(_FakeTensor((1, 8)), return_dict=False)
        self.assertEqual(len(wrapper._cache), 0)
        state["stream"] = 99
        state["capturing"] = True
        wrapper(_FakeTensor((1, 8)), return_dict=False)
        self.assertEqual(len(wrapper._cache), 0)
        state["capturing"] = False
        wrapper(_FakeTensor((1, 8)), return_dict=False)
        wrapper(_FakeTensor((1, 16)), return_dict=False)
        wrapper(_FakeTensor((1, 24)), return_dict=False)
        self.assertEqual(len(wrapper._cache), 2)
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
