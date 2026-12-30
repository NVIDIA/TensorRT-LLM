# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Beam registration, scale loading and the documented serving entry points on CPU."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml

from tensorrt_llm._torch.modeling_v2.models.beam import routing
from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import (  # noqa: E501
    weights,
)
from tensorrt_llm.bindings.BuildInfo import ENABLE_MULTI_DEVICE
from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig, TorchLlmArgs
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.tokenizer import TransformersTokenizer

pytestmark = pytest.mark.cpu_only

_ENV = weights.KV_CACHE_SCALES_ENV
_REPO = Path(__file__).resolve().parents[7]
_RECIPES = {
    mode: _REPO / f"examples/configs/curated/beam-nvfp4-dflash2-fp8kv-{mode}.yaml"
    for mode in ("aggregated", "aggregated-go", "disagg-ctx", "disagg-gen")
}
_TARGET_SCALES = {"layers": 52, "scales": {str(i): 1.0 for i in range(52)}}


@pytest.fixture(autouse=True)
def _no_inherited_scale_table(monkeypatch):
    monkeypatch.delenv(_ENV, raising=False)


def _scale_file(path: Path) -> str:
    path.write_text(json.dumps({"target": _TARGET_SCALES}))
    return str(path)


def _tokenizer_dir(path: Path) -> str:
    """A generated Beam config and fast tokenizer, with no tokenizer-class metadata."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    from tensorrt_llm._torch.configs import BeamConfig

    words = ["<unk>", "What", "is", "12", "plus", "7", "?"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(BeamConfig().to_dict()))
    tokenizer.save(str(path / "tokenizer.json"))
    return str(path)


def _drafter_dir(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}")
    return str(path)


def _fresh(script: str, *args: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", script, *args], capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.parametrize("mode", ["off", "auto", "require"])
def test_legacy_recipe_format(mode):
    settings = dict(
        model="unused", skip_tokenizer_init=True, checkpoint_format="beam_nvfp4", modeling_v2=mode
    )
    if mode == "require":
        assert TorchLlmArgs(**settings).checkpoint_format == "HF"
    else:
        with pytest.raises(ValueError, match="modeling_v2='require'"):
            TorchLlmArgs(**settings)


def test_hf_checkpoint_loading_does_not_require_modeling_v2():
    args = TorchLlmArgs.model_construct(modeling_v2="off")
    assert args.validate_checkpoint_format() is args
    assert args.checkpoint_format == "HF"


def test_server_registration_and_tokenizer_pickle(tmp_path):
    _fresh(
        """
import pickle
import sys

from tensorrt_llm.llmapi.reasoning_parser import ReasoningParserFactory
from tensorrt_llm.tokenizer import TransformersTokenizer, load_hf_tokenizer
from transformers import PreTrainedTokenizerFast

parser = ReasoningParserFactory.create_reasoning_parser("beam_harmony_text")
assert type(parser).__name__ == "BeamHarmonyTextParser"
tokenizer = load_hf_tokenizer(sys.argv[1], trust_remote_code=False)
assert isinstance(tokenizer.tokenizer, PreTrainedTokenizerFast)
copy = pickle.loads(pickle.dumps(tokenizer))
assert type(copy) is TransformersTokenizer
text = "What is 12 plus 7 ?"
assert copy.encode(text) == tokenizer.encode(text) == [1, 2, 3, 4, 5, 6]
assert copy.encode(text, truncation=True, max_length=3) == [4, 5, 6]
assert "tensorrt_llm._torch.pyexecutor.model_loader" not in sys.modules
assert "tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.modeling" not in sys.modules
""",
        _tokenizer_dir(tmp_path / "ckpt"),
    )


@pytest.mark.parametrize(
    "contents,reason",
    [
        (None, "No such file"),
        ("{not json", "Expecting"),
        ("[1, 2]", "JSON object"),
        (json.dumps({"target": {"layers": 52}}), "'scales' map"),
    ],
    ids=["missing", "malformed", "not-object", "bad-target"],
)
def test_unusable_environment_table_fails_scale_resolution(tmp_path, monkeypatch, contents, reason):
    path = tmp_path / "scales.json"
    if contents is not None:
        path.write_text(contents)
    monkeypatch.setenv(_ENV, str(path))
    with pytest.raises(ValueError, match=reason) as raised:
        weights.resolve_kv_cache_scales(fp8=True)
    assert str(raised.value).startswith(f"{_ENV}=")


def _target(algo, drafter=None):
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.modeling import (
        ModelingV2BeamFullModelNvfp4Sm103Tp4 as Target,
    )

    target = Target.__new__(Target)
    target.__dict__.update(
        checkpoint_dir="/target",
        kv_cache_quant_algo=algo,
        draft_model=drafter,
        model_config=SimpleNamespace(mapping=None, extra_attrs={}),
        model=mock.Mock(diagnostics=False, kv_cache_scales=(1.0,) * 52),
    )
    return target


@pytest.fixture
def gather(monkeypatch: pytest.MonkeyPatch) -> mock.Mock:
    from tensorrt_llm._torch.distributed import Distributed

    allgather = mock.Mock(side_effect=lambda identity: [identity] * 4)
    monkeypatch.setattr(
        Distributed, "get", staticmethod(lambda mapping: SimpleNamespace(allgather=allgather))
    )
    return allgather


def test_target_load_carries_the_agreed_table(tmp_path, gather):
    table = weights.read_kv_cache_scales(_scale_file(tmp_path / "scales.json"))
    draft = mock.Mock()
    model = _target(QuantAlgo.FP8, drafter=draft)
    model.model_config.extra_attrs["beam_kv_cache_scales"] = table
    model.load_checkpoint("/target")
    model.model.load.assert_called_once_with("/target", record_digests=False)
    model.model.set_kv_cache_fp8.assert_called_once_with(table["target"])
    draft.set_kv_cache_scales.assert_not_called()
    gather.assert_called_once_with((table["sha256"], table["target"]))
    bf16 = _target(None)
    bf16.load_checkpoint("/target")
    bf16.model.set_kv_cache_fp8.assert_not_called()
    gather.assert_called_with(None)


@pytest.mark.parametrize(
    "algo,table,drafter,reason",
    [
        ("FP8", None, True, "needs the FP8"),
        (None, "full", False, "the KV cache is BF16"),
    ],
    ids=["fp8-without-table", "bf16-with-table"],
)
def test_target_load_refuses_a_table_that_does_not_match_the_kv_cache(
    tmp_path, gather, algo, table, drafter, reason
):
    tables = {
        None: None,
        "full": weights.read_kv_cache_scales(_scale_file(tmp_path / "full.json")),
    }
    model = _target(QuantAlgo.FP8 if algo else None, drafter=object() if drafter else None)
    model.model_config.extra_attrs["beam_kv_cache_scales"] = tables[table]
    with pytest.raises(ValueError, match=reason):
        model.load_checkpoint("/target")
    model.model.load.assert_not_called()
    gather.assert_called_once()


def test_scale_count_mismatch_stops_before_weight_load(tmp_path, gather):
    table = weights.read_kv_cache_scales(_scale_file(tmp_path / "scales.json"))
    table["target"] = table["target"][:-1]
    drafter = mock.Mock(config=SimpleNamespace(num_hidden_layers=5))
    model = _target(QuantAlgo.FP8, drafter=drafter)
    model.model.load.side_effect = AssertionError("invalid scales reached the weight loader")
    model.model_config.extra_attrs["beam_kv_cache_scales"] = table
    with pytest.raises(ValueError, match="target.*got 51"):
        model.load_checkpoint("/target")
    gather.assert_called_once()
    model.model.load.assert_not_called()


def test_target_load_refuses_ranks_with_different_tables(tmp_path, gather):
    table = weights.read_kv_cache_scales(_scale_file(tmp_path / "scales.json"))
    gather.side_effect = lambda identity: [identity, None, identity, identity]
    model = _target(QuantAlgo.FP8, drafter=object())
    with pytest.raises(ValueError, match="ranks hold different FP8 KV-cache scale tables"):
        model.model_config.extra_attrs["beam_kv_cache_scales"] = table
        model.load_checkpoint("/target")
    model.model.load.assert_not_called()


@pytest.mark.skipif(not ENABLE_MULTI_DEVICE, reason="multi-device required")
def test_scale_settings_reach_spawned_ranks(tmp_path, monkeypatch):
    """The MPI session forwards both recipe settings to every spawned rank."""
    from tensorrt_llm.llmapi.mpi_session import MpiPoolSession

    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    scales = _scale_file(tmp_path / "scales.json")
    monkeypatch.setenv(_ENV, scales)
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    session = MpiPoolSession(n_workers=2, wait_shutdown=True)
    try:
        assert session.submit_sync(os.getenv, _ENV) == [scales, scales]
        assert session.submit_sync(os.getenv, "TRTLLM_SKIP_KV_CACHE_ESTIMATION") == ["1", "1"]
    finally:
        session.shutdown()


def _materialize(recipe: Path, tmp_path: Path, drafter: str) -> str:
    text = recipe.read_text()
    config = yaml.safe_load(text)
    assert config["speculative_config"]["speculative_model"] == "<DRAFTER_CHECKPOINT>"
    path = tmp_path / recipe.name
    path.write_text(text.replace("<DRAFTER_CHECKPOINT>", drafter))
    return str(path)


def _serve_llm_kwargs(model: str, config: str, *extra: str) -> dict:
    """The keyword arguments trtllm-serve hands to the LLM constructor (server mocked)."""
    from tensorrt_llm.commands.serve import main as serve_main

    llm = mock.Mock()
    with (
        mock.patch.dict(os.environ),
        mock.patch("tensorrt_llm.commands.serve.get_is_diffusion_only_model", return_value=False),
        mock.patch("tensorrt_llm.commands.serve.device_count", return_value=4),
        mock.patch("tensorrt_llm.commands.serve.PyTorchLLM", llm),
        mock.patch("tensorrt_llm.commands.serve.OpenAIServer"),
        mock.patch("tensorrt_llm.commands.serve.uvloop.run"),
    ):
        serve_main(
            args=[
                model,
                "--config",
                config,
                "--port",
                "18999",
                "--num_serve_frontends",
                "1",
                *extra,
            ],
            standalone_mode=False,
        )
    llm.assert_called_once()
    assert llm.call_args.kwargs["num_serve_frontends"] == 1
    return llm.call_args.kwargs


@pytest.fixture
def cuda_shape(monkeypatch):
    props = SimpleNamespace(major=10, minor=3)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 4)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_properties", lambda *a, **k: props)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda *a, **k: (10, 3))


def _check_settings(
    args: TorchLlmArgs, drafter: str, *, graphs: bool = False, disagg: bool = False
) -> None:
    assert args.modeling_v2 == "require" and args.checkpoint_format == "HF"
    assert args.checkpoint_loader is None
    assert routing.engine_refusal(args, args.speculative_config) is None
    transfer = args.cache_transceiver_config
    if disagg:
        assert transfer is not None
        assert (transfer.backend, transfer.transceiver_runtime) == ("NIXL", "PYTHON")
    else:
        assert transfer is None
    assert args.reasoning_parser == "beam_harmony_text" and args.attn_backend == "TRTLLM"
    assert (args.tensor_parallel_size, args.pipeline_parallel_size) == (4, 1)
    assert (args.moe_tensor_parallel_size, args.moe_expert_parallel_size) == (4, 1)
    assert not args.enable_attention_dp and args.enable_chunked_prefill
    limits = (8, 131072, 8192) if disagg else (64, 1048576, 8192)
    assert (args.max_batch_size, args.max_seq_len, args.max_num_tokens) == limits
    cache = args.kv_cache_config
    assert cache.dtype == "fp8" and cache.max_tokens == (1048576 if disagg else 4456448)
    assert cache.tokens_per_block == 32
    assert (
        cache.enable_block_reuse
        and not cache.enable_partial_reuse
        and cache.use_kv_cache_manager_v2
    )
    spec = args.speculative_config
    assert type(spec) is DFlashDecodingConfig
    assert str(spec.speculative_model) == drafter
    assert (spec.max_draft_len, spec.attention_backend) == (7, "TRTLLM")
    assert args.disable_overlap_scheduler is (not graphs)
    if graphs:
        assert args.cuda_graph_config is not None
        sizes = [1, 2, 4, 8] if disagg else [1, 2, 4, 8, 16, 32, 64]
        assert args.cuda_graph_config.batch_sizes == sizes
        assert args.cuda_graph_config.enable_padding
    else:
        assert args.cuda_graph_config is None


def _engine_tokenizer(args):
    from tensorrt_llm.llmapi.llm import BaseLLM

    frontend = SimpleNamespace(args=args, _is_remote_engine_frontend=False)
    return BaseLLM._try_load_tokenizer(frontend)


def test_baseline_recipe_effective_settings_through_trtllm_serve(tmp_path, cuda_shape):
    model = _tokenizer_dir(tmp_path / "ckpt")
    config = _REPO / "examples/configs/curated/beam-nvfp4-bf16kv-baseline.yaml"
    args = TorchLlmArgs(**_serve_llm_kwargs(model, str(config)))
    assert args.max_num_tokens == 8192
    assert args.kv_cache_config.tokens_per_block == 32


@pytest.mark.parametrize("mode", sorted(_RECIPES))
def test_recipe_effective_settings_through_trtllm_serve(tmp_path, cuda_shape, mode):
    """Every pinned value, including explicit false/null, survives the CLI's defaults."""

    model = _tokenizer_dir(tmp_path / "ckpt")
    drafter = _drafter_dir(tmp_path / "drafter")
    config = _materialize(_RECIPES[mode], tmp_path, drafter)
    role = {"disagg-ctx": "CONTEXT", "disagg-gen": "GENERATION"}.get(mode)
    extra = ("--server_role", role) if role else ()
    kwargs = _serve_llm_kwargs(model, config, *extra)
    if role:
        assert kwargs["env_overrides"]["TRTLLM_DISAGG_ROLE"] == role.lower()
    graphs = mode in ("aggregated-go", "disagg-gen")
    assert (kwargs["cuda_graph_config"] is not None) == graphs
    assert kwargs["enable_chunked_prefill"] is True
    args = TorchLlmArgs(**kwargs)
    assert str(args.model) == model
    assert isinstance(_engine_tokenizer(args), TransformersTokenizer)
    _check_settings(args, drafter, graphs=graphs, disagg=role is not None)


def test_recipe_scale_validation_and_override(tmp_path, cuda_shape, monkeypatch):
    default = weights.resolve_kv_cache_scales(fp8=True)
    assert default["target"] == (1.0,) * 52
    assert "draft" not in default
    assert weights.resolve_kv_cache_scales(fp8=False) is None
    for invalid in ("", "relative.json"):
        monkeypatch.setenv(_ENV, invalid)
        with pytest.raises(ValueError, match="absolute path"):
            weights.resolve_kv_cache_scales(fp8=True)

    model = _tokenizer_dir(tmp_path / "ckpt")
    config = _materialize(_RECIPES["aggregated"], tmp_path, _drafter_dir(tmp_path / "drafter"))
    scale_file = tmp_path / "override.json"
    scale_file.write_text(json.dumps({"target": {"layers": 52, "scale": 2.0}}))
    recipe = yaml.safe_load(Path(config).read_text())
    recipe["env_overrides"] = {_ENV: str(scale_file)}
    Path(config).write_text(yaml.safe_dump(recipe))
    args = TorchLlmArgs(**_serve_llm_kwargs(model, config, "--max_batch_size", "4"))
    table = weights.resolve_kv_cache_scales(fp8=True, env_overrides=args.env_overrides)
    assert table["target"] == (2.0,) * 52
    assert table["source"] == str(scale_file)
    scale_file.unlink()
    with pytest.raises(ValueError, match=_ENV):
        weights.resolve_kv_cache_scales(fp8=True, env_overrides=args.env_overrides)
    assert args.max_batch_size == 4
    assert args.cuda_graph_config is None and args.disable_overlap_scheduler
    assert args.kv_cache_config.dtype == "fp8" and args.enable_chunked_prefill


def test_documented_llm_api_example_matches_the_recipe(tmp_path, cuda_shape, monkeypatch):
    """Check the guide and CLI against the same deployment settings."""

    guide = _REPO / "docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md"
    monkeypatch.chdir(_REPO)
    section = guide.read_text().split("### Python LLM API\n", 1)[1]
    example = section.split("```python\n", 1)[1].split("\n```", 1)[0]
    model = _tokenizer_dir(tmp_path / "ckpt")
    drafter = _drafter_dir(tmp_path / "drafter")
    example = example.replace("<TARGET_CHECKPOINT>", model).replace("<DRAFTER_CHECKPOINT>", drafter)

    class ReachedLLM(Exception):
        """Stop the documented example before it loads weights or runs inference."""

    with (
        mock.patch.dict(os.environ),
        mock.patch("tensorrt_llm.LLM", side_effect=ReachedLLM) as llm,
        pytest.raises(ReachedLLM),
    ):
        exec(compile(example, str(guide), "exec"), {})

    llm.assert_called_once()
    documented = TorchLlmArgs(**llm.call_args.kwargs)
    assert str(documented.model) == model
    _check_settings(documented, drafter)
    assert isinstance(_engine_tokenizer(documented), TransformersTokenizer)
