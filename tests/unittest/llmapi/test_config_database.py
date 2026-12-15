# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""L0 tests for validating curated and database YAML configs against TorchLlmArgs."""

from pathlib import Path
from unittest import mock

import pytest
import yaml
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from starlette.middleware.base import BaseHTTPMiddleware

from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
from tensorrt_llm.commands.serve import main as serve_main
from tensorrt_llm.llmapi import llm_args as llm_args_module
from tensorrt_llm.serve.middleware.user_middleware import _apply_fastapi_middlewares

from .yaml_validation_harness import (
    assert_no_default_valued_leaves,
    collect_yaml_files,
    load_yaml_dict,
    mock_cuda_for_schema_validation,
    validate_torch_llm_args_config,
)

pytestmark = pytest.mark.cpu_only


CONFIG_ROOT = Path(__file__).parents[3] / "examples" / "configs"
REPO_ROOT = CONFIG_ROOT.parent.parent
CURATED_DIR = CONFIG_ROOT / "curated"
DATABASE_DIR = CONFIG_ROOT / "database"

# curated/eplb/ holds MoE expert-placement tables that curated configs reference through
# moe_config.load_balancer; like lookup.yaml they are not standalone serving configs.
CURATED_EPLB_DIR = CURATED_DIR / "eplb"
CURATED_CONFIGS = [
    path
    for path in collect_yaml_files(CURATED_DIR, "**/*.yaml", exclude_names={"lookup.yaml"})
    if CURATED_EPLB_DIR not in path.parents
]
DATABASE_CONFIGS = collect_yaml_files(DATABASE_DIR, "**/*.yaml", exclude_names={"lookup.yaml"})
ALL_CONFIGS = sorted(CURATED_CONFIGS + DATABASE_CONFIGS)
ALL_LOOKUP_PATHS = sorted((DATABASE_DIR / "lookup.yaml", CURATED_DIR / "lookup.yaml"))


class _HeaderMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers["x-class-middleware"] = "enabled"
        return response


async def _header_middleware(request, call_next):
    response = await call_next(request)
    response.headers["x-function-middleware"] = "enabled"
    return response


def _load_config_path_to_lookup_entry() -> dict[str, dict]:
    """Build config_path -> {model, arch?} from database and curated lookup.yaml files.

    A curated recipe-page record (``config_paths``, no model) maps each of its configs to an
    entry without model or architecture.
    """
    result = {}
    for lookup_path in ALL_LOOKUP_PATHS:
        if not lookup_path.exists():
            continue
        with open(lookup_path, encoding="utf-8") as f:
            entries = yaml.safe_load(f)
        if not entries:
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for key in entry.get("config_paths", []):
                result[key] = {"model": None, "arch": None}
            if "config_path" not in entry:
                continue
            key = entry["config_path"]
            result[key] = {"model": entry.get("model"), "arch": entry.get("arch")}
    return result


_CONFIG_PATH_TO_ENTRY = _load_config_path_to_lookup_entry()

# A recipe qualified as one exact deployment pins settings that equal today's defaults, so that
# a changed default cannot silently change the configuration that was qualified.
_BEAM_PINNED_DEFAULTS = (
    "pipeline_parallel_size",
    "enable_attention_dp",
    "attn_backend",
    "enable_chunked_prefill",
    "max_num_tokens",
    "kv_cache_config.enable_block_reuse",
    "kv_cache_config.use_kv_cache_manager_v2",
)
_PINNED_DEFAULT_LEAVES = {
    "examples/configs/curated/beam-nvfp4-bf16kv-baseline.yaml": (
        "kv_cache_config.dtype",
        "kv_cache_config.tokens_per_block",
        "max_num_tokens",
    ),
    "examples/configs/curated/beam-nvfp4-dflash2-fp8kv-aggregated.yaml": _BEAM_PINNED_DEFAULTS,
}


def _get_default_values_for_config(config_path: Path) -> dict:
    """Get the default values for a config path.

    Some models may have custom default values that are different from the global defaults.
    Based on the model architecture, get the default values that are actually applied.
    """
    try:
        config_key = config_path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        config_key = None
    entry = _CONFIG_PATH_TO_ENTRY.get(config_key) if config_key else None
    global_default = llm_args_module.TorchLlmArgs(
        model="dummy/model", skip_tokenizer_init=True
    ).model_dump(mode="json")
    if not entry or not entry.get("arch") or not entry.get("model"):
        return global_default

    model = entry["model"]
    arch = entry["arch"]
    model_cls = get_registered_model_class(arch)
    if model_cls is None and model == "moonshotai/Kimi-K3.1-Pro":
        # The GB300 DEP16 recipe uses a modeling_v2-only architecture.
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__dep.modeling import (
            ModelingV2KimiK31ProMxfp4Sm103Dep,
        )

        model_cls = ModelingV2KimiK31ProMxfp4Sm103Dep
    if not model_cls or not hasattr(model_cls, "get_model_defaults"):
        return global_default

    base_args = llm_args_module.TorchLlmArgs(model=model, skip_tokenizer_init=True).model_dump(
        mode="json"
    )

    model_defaults = model_cls.get_model_defaults(base_args)
    base_args.update(model_defaults)
    return base_args


@pytest.fixture(autouse=True)
def mock_gpu_environment():
    """Mock GPU functions for CPU-only schema test execution."""
    with mock_cuda_for_schema_validation():
        yield


def get_config_id(config_path: Path) -> str:
    return str(config_path.relative_to(CONFIG_ROOT))


def _assert_kv_cache_block_reuse_policy(config_dict: dict) -> None:
    assert config_dict.get("kv_cache_config", {}).get("enable_block_reuse") is not False, (
        "KV cache block reuse should not be disabled"
    )


@pytest.mark.part0
@pytest.mark.parametrize("config_path", ALL_CONFIGS, ids=get_config_id)
def test_database_yaml_config_validates_against_llm_args(config_path: Path):
    config_dict = load_yaml_dict(config_path)
    validate_torch_llm_args_config(config_dict, config_path)


@pytest.mark.part0
@pytest.mark.parametrize("config_path", ALL_CONFIGS, ids=get_config_id)
def test_database_yaml_config_does_not_disable_kv_cache_block_reuse(config_path: Path):
    config_dict = load_yaml_dict(config_path)
    _assert_kv_cache_block_reuse_policy(config_dict)


def _discriminator_tags_in_use(config_dict: dict) -> list[str]:
    """Tags of discriminated-union sections that also set other fields.

    Such a section cannot parse without its tag, so it names the member even where a model
    default selects the same one (Qwen4-Exp defaults `sparse_attention_config` to QSA).
    """
    tags = []
    for section, tag in (("sparse_attention_config", "algorithm"),):
        value = config_dict.get(section)
        if isinstance(value, dict) and tag in value and len(value) > 1:
            tags.append(f"{section}.{tag}")
    return tags


@pytest.mark.part0
@pytest.mark.parametrize("config_path", ALL_CONFIGS, ids=get_config_id)
def test_database_yaml_config_does_not_set_default_leaves(config_path: Path):
    config_dict = load_yaml_dict(config_path)
    default_cfg = _get_default_values_for_config(config_path)
    pinned = _PINNED_DEFAULT_LEAVES.get(config_path.relative_to(REPO_ROOT).as_posix(), ())
    assert_no_default_valued_leaves(config_dict, default_cfg, allowlist=[*_discriminator_tags_in_use(config_dict), *pinned])


@pytest.mark.part0
def test_database_yaml_config_count():
    assert len(ALL_CONFIGS) > 0, "No curated or database config files found"


@pytest.mark.part0
def test_all_configs_have_lookup_entry():
    """Every config in ALL_CONFIGS must have an entry in the lookup files (ALL_LOOKUP_PATHS)."""
    config_keys = {p.relative_to(REPO_ROOT).as_posix() for p in ALL_CONFIGS}
    lookup_keys = set(_CONFIG_PATH_TO_ENTRY)
    missing = config_keys - lookup_keys
    assert not missing, (
        "The following configs have no entry in the lookup files. "
        "Add each to the appropriate lookup.yaml file:\n" + "\n".join(sorted(missing))
    )


@pytest.mark.part0
def test_all_lookup_entries_have_arch():
    """Every entry in the lookup files must have the required 'arch' field."""
    entries_missing_arch = []
    for lookup_path in ALL_LOOKUP_PATHS:
        if not lookup_path.exists():
            continue
        with open(lookup_path, encoding="utf-8") as f:
            entries = yaml.safe_load(f)
        if not entries:
            continue
        for entry in entries:
            if not isinstance(entry, dict) or "config_path" not in entry:
                continue
            config_path = entry.get("config_path", "")
            if not entry.get("arch"):
                entries_missing_arch.append(
                    f"  {lookup_path.relative_to(REPO_ROOT)}: {config_path}"
                )
    assert not entries_missing_arch, (
        "The following lookup entries are missing the required 'arch' field. "
        "Add 'arch: <MODEL_CLASS_MAPPING key>' to each entry:\n"
        + "\n".join(sorted(entries_missing_arch))
    )


def _serve_cli_args(config_path: Path, port: int = 17999):
    """CLI argv for serve, like: trtllm-serve <model> --config <config.yaml> --port <port>."""
    return [
        "dummy/model",
        "--config",
        str(config_path),
        "--port",
        str(port),
        # With more than one frontend, launch_server spawns attached frontend
        # processes by re-executing sys.argv (here: the pytest command line);
        # a single frontend keeps the real launch_server in-process. Passing
        # the flag skips the default frontend-count resolution, so this test
        # covers the single-frontend path only.
        "--num_serve_frontends",
        "1",
    ]


async def _noop_serve(_host, _port, _sockets=None):
    pass


class _MockOpenAIServer:
    def __init__(self, generator, model, **kwargs):
        self.generator = generator
        self.model = model
        # launch_server registers --middleware objects on the server's app.
        self.app = FastAPI()

    def __call__(self, host, port, sockets=None):
        return _noop_serve(host, port, sockets)


@pytest.mark.part0
@pytest.mark.parametrize("config_path", ALL_CONFIGS, ids=get_config_id)
def test_database_yaml_config_serve_cli(config_path: Path):
    """Invoke serve via CLI (as a user would); Click supplies defaults; server/LLM mocked."""
    mock_llm = mock.Mock()
    mock_pytorch_llm = mock.Mock(return_value=mock_llm)

    with (
        mock.patch("tensorrt_llm.commands.serve.get_is_diffusion_only_model", return_value=False),
        mock.patch("tensorrt_llm.commands.serve.device_count", return_value=1),
        mock.patch("tensorrt_llm.commands.serve.PyTorchLLM", mock_pytorch_llm),
        mock.patch("tensorrt_llm.commands.serve.OpenAIServer", _MockOpenAIServer),
    ):
        serve_main(args=_serve_cli_args(config_path), standalone_mode=False)
    mock_pytorch_llm.assert_called_once()
    call_kwargs = mock_pytorch_llm.call_args[1]
    llm_args_module.TorchLlmArgs(**call_kwargs)


def test_apply_fastapi_middlewares_supports_class_and_function():
    app = FastAPI()

    @app.get("/health")
    async def health():
        return JSONResponse({"ok": True})

    _apply_fastapi_middlewares(
        app,
        [
            f"{__name__}._HeaderMiddleware",
            f"{__name__}._header_middleware",
        ],
    )

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.headers["x-class-middleware"] == "enabled"
    assert response.headers["x-function-middleware"] == "enabled"


def test_serve_cli_passes_middlewares_to_launch_server():
    middleware = (
        f"{__name__}._HeaderMiddleware",
        f"{__name__}._header_middleware",
    )

    with (
        mock.patch("tensorrt_llm.commands.serve.get_is_diffusion_only_model", return_value=False),
        mock.patch("tensorrt_llm.commands.serve.device_count", return_value=1),
        mock.patch("tensorrt_llm.commands.serve.launch_server") as mock_launch_server,
    ):
        serve_main(
            args=[
                "dummy/model",
                "--middleware",
                middleware[0],
                "--middleware",
                middleware[1],
            ],
            standalone_mode=False,
        )

    assert mock_launch_server.call_count == 1
    assert mock_launch_server.call_args.kwargs["middleware"] == middleware


def test_serve_cli_enable_visual_gen_routes_to_visual_gen():
    with (
        mock.patch(
            "tensorrt_llm.commands.serve.get_is_diffusion_only_model",
            return_value=False,
        ),
        mock.patch("tensorrt_llm.commands.serve.launch_server") as mock_launch_server,
        mock.patch(
            "tensorrt_llm.commands.serve.launch_visual_gen_server"
        ) as mock_launch_visual_gen_server,
    ):
        serve_main(
            args=["dummy/model", "--enable_visual_gen"],
            standalone_mode=False,
        )

    mock_launch_server.assert_not_called()
    mock_launch_visual_gen_server.assert_called_once()
    visual_gen_kwargs = mock_launch_visual_gen_server.call_args.kwargs
    assert visual_gen_kwargs["host"] == "localhost"
    assert visual_gen_kwargs["port"] == 8000
    assert visual_gen_kwargs["model"] == "dummy/model"
    assert visual_gen_kwargs["visual_gen_args"] is None


def test_serve_cli_forwards_the_media_load_pool_size_to_visual_gen():
    with (
        mock.patch(
            "tensorrt_llm.commands.serve.get_is_diffusion_only_model",
            return_value=False,
        ),
        mock.patch(
            "tensorrt_llm.commands.serve.launch_visual_gen_server"
        ) as mock_launch_visual_gen_server,
    ):
        serve_main(
            args=["dummy/model", "--enable_visual_gen", "--num_media_load_workers", "3"],
            standalone_mode=False,
        )

    assert mock_launch_visual_gen_server.call_args.kwargs["media_load_workers"] == 3


def test_serve_cli_rejects_middleware_with_grpc():
    with (
        mock.patch("tensorrt_llm.commands.serve.get_is_diffusion_only_model", return_value=False),
        mock.patch("tensorrt_llm.commands.serve.device_count", return_value=1),
    ):
        with pytest.raises(ValueError, match="Argument 'middleware' is not supported"):
            serve_main(
                args=[
                    "dummy/model",
                    "--grpc",
                    "--middleware",
                    f"{__name__}._HeaderMiddleware",
                ],
                standalone_mode=False,
            )
