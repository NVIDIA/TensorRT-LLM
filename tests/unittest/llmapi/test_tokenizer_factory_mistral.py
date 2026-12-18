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
"""A Mistral-native checkpoint directory loads through ``MistralTokenizer``.

Such a directory ships mistral-common's ``tekken.json`` and is not a complete HF
checkpoint (``config.json`` and ``tokenizer.json``). AutoTokenizer converts
``tekken.json`` into a fast tokenizer whose ids lack the special-token offset and
whose ``encode`` adds no BOS, so both ``tokenizer_factory`` and
``load_hf_tokenizer`` (the path the LLM, the post-processing workers and the
routers take when no tokenizer is given) must read it through the
``mistral_common`` alias instead. A complete HF checkpoint keeps the
AutoTokenizer path, even with a ``tekken.json`` beside it.
"""

import hashlib
import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest
from test_common.mistral_tekken import (
    HF_TOKENIZER_IDS,
    HF_TOKENIZER_TEXT,
    bundled_tekken_file,
    write_hf_tokenizer,
)

pytest.importorskip("mistral_common")

from mistral_common.tokens.tokenizers.mistral import (  # noqa: E402
    MistralTokenizer as MistralCommonTokenizer,
)

from tensorrt_llm._torch.models.checkpoints.mistral.tokenizer import MistralTokenizer  # noqa: E402
from tensorrt_llm.tokenizer import (  # noqa: E402
    TransformersTokenizer,
    load_hf_tokenizer,
    tokenizer_factory,
)

pytestmark = pytest.mark.cpu_only

PROMPT = "The capital of France is"


@pytest.fixture(scope="module")
def tekken_dir(tmp_path_factory) -> Path:
    model_dir = tmp_path_factory.mktemp("tekken_only")
    shutil.copy(bundled_tekken_file(), model_dir / "tekken.json")
    return model_dir


@pytest.fixture(scope="module")
def mistral_common_ids(tekken_dir) -> list:
    mistral = MistralCommonTokenizer.from_file(str(tekken_dir / "tekken.json"))
    return mistral.instruct_tokenizer.tokenizer.encode(PROMPT, bos=True, eos=False)


def _assert_reads_like_mistral_common(tokenizer, expected_ids):
    assert type(tokenizer) is MistralTokenizer
    assert expected_ids[0] == tokenizer.bos_token_id == 1
    assert tokenizer.encode(PROMPT) == expected_ids
    # The call the LLM's input processor makes.
    assert tokenizer.encode(PROMPT, add_special_tokens=True) == expected_ids
    assert tokenizer.decode(expected_ids, skip_special_tokens=True) == PROMPT


def test_a_tekken_directory_reads_through_mistral_common(tekken_dir, mistral_common_ids):
    for tokenizer in (load_hf_tokenizer(str(tekken_dir)), tokenizer_factory(tekken_dir)):
        _assert_reads_like_mistral_common(tokenizer, mistral_common_ids)


@pytest.fixture
def tokenizer_json_dir(tmp_path) -> Path:
    """A complete HF checkpoint directory (config.json, tokenizer.json) beside a tekken.json."""
    write_hf_tokenizer(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral"}))
    shutil.copy(bundled_tekken_file(), tmp_path / "tekken.json")
    return tmp_path


def test_hf_checkpoint_directory_keeps_the_transformers_path(tokenizer_json_dir, tmp_path_factory):
    expected = TransformersTokenizer.from_pretrained(str(tokenizer_json_dir)).encode(
        HF_TOKENIZER_TEXT
    )
    assert expected == HF_TOKENIZER_IDS
    for tokenizer in (
        load_hf_tokenizer(str(tokenizer_json_dir)),
        tokenizer_factory(str(tokenizer_json_dir)),
    ):
        assert type(tokenizer) is TransformersTokenizer
        assert tokenizer.encode(HF_TOKENIZER_TEXT) == expected

    nested_root = tmp_path_factory.mktemp("nested_dual_format")
    shutil.copytree(tokenizer_json_dir, nested_root / "tokenizer")
    for force_download in (False, True):
        nested_tok = TransformersTokenizer.from_pretrained(
            str(nested_root),
            subfolder="tokenizer",
            force_download=force_download,
        )
        assert type(nested_tok) is TransformersTokenizer
        assert nested_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS

    single_file_tok = tokenizer_factory(
        str(tokenizer_json_dir / "tokenizer.json"), tokenizer_type="bert"
    )
    assert type(single_file_tok) is TransformersTokenizer
    assert single_file_tok.encode(HF_TOKENIZER_TEXT, add_special_tokens=False) == HF_TOKENIZER_IDS


def test_tokenizer_json_without_a_config_reads_through_mistral_common(
    tokenizer_json_dir, mistral_common_ids
):
    """A Mistral-native directory that also ships HF tokenizer files is still native."""
    from transformers import MistralConfig

    (tokenizer_json_dir / "config.json").unlink()
    for tokenizer in (
        load_hf_tokenizer(str(tokenizer_json_dir)),
        tokenizer_factory(str(tokenizer_json_dir)),
    ):
        _assert_reads_like_mistral_common(tokenizer, mistral_common_ids)

    direct = TransformersTokenizer.from_pretrained(str(tokenizer_json_dir), config=MistralConfig())
    assert direct.encode(PROMPT) == mistral_common_ids


def test_transformers_tokenizer_preserves_tekken_only_mistral_bos(
    tmp_path: Path, mistral_common_ids
) -> None:
    """Direct TransformersTokenizer loads keep native Tekken BOS when no tokenizer.json exists."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral"}))
    shutil.copy(bundled_tekken_file(), tmp_path / "tekken.json")

    tokenizer = TransformersTokenizer.from_pretrained(str(tmp_path))

    assert tokenizer.encode(PROMPT) == mistral_common_ids


def test_transformers_tokenizer_hub_id_matches_local_dual_format_and_explicit_override(
    tmp_path_factory, tokenizer_json_dir: Path, mistral_common_ids
) -> None:
    """Hub ID loads match local HF precedence and respect cache_dir, revision, and overrides."""
    tekken_rev = "1111111111111111111111111111111111111111"
    dual_rev = "0123456789abcdef0123456789abcdef01234567"
    repo_id = "org/dual-format-mistral"
    cache_dir = tmp_path_factory.mktemp("hf_cache")
    repo_cache = cache_dir / "models--org--dual-format-mistral"
    (repo_cache / "refs").mkdir(parents=True)
    (repo_cache / "refs" / "main").write_text(tekken_rev)
    (repo_cache / "refs" / "dual").write_text(dual_rev)

    tekken_snapshot = repo_cache / "snapshots" / tekken_rev
    tekken_snapshot.mkdir(parents=True)
    (tekken_snapshot / "config.json").write_text(json.dumps({"model_type": "mistral"}))
    shutil.copy(bundled_tekken_file(), tekken_snapshot / "tekken.json")

    dual_snapshot = repo_cache / "snapshots" / dual_rev
    shutil.copytree(tokenizer_json_dir, dual_snapshot)

    local_ids = TransformersTokenizer.from_pretrained(str(tokenizer_json_dir)).encode(
        HF_TOKENIZER_TEXT
    )
    hub_tok = TransformersTokenizer.from_pretrained(
        repo_id, cache_dir=str(cache_dir), revision="dual", local_files_only=True
    )
    assert hub_tok.encode(HF_TOKENIZER_TEXT) == local_ids == HF_TOKENIZER_IDS

    path_hub_tok = tokenizer_factory(
        Path(repo_id), cache_dir=str(cache_dir), revision="dual", local_files_only=True
    )
    assert type(path_hub_tok) is TransformersTokenizer
    assert path_hub_tok.encode(HF_TOKENIZER_TEXT) == local_ids == HF_TOKENIZER_IDS

    tekken_only_hub = TransformersTokenizer.from_pretrained(
        repo_id, cache_dir=str(cache_dir), local_files_only=True
    )
    assert tekken_only_hub.encode(PROMPT) == mistral_common_ids

    explicit_mistral = TransformersTokenizer.from_pretrained(
        repo_id,
        cache_dir=str(cache_dir),
        revision="dual",
        local_files_only=True,
        mistral_format=True,
    )
    assert explicit_mistral.encode(PROMPT) == mistral_common_ids


@pytest.fixture
def local_hub_server(tokenizer_json_dir: Path, monkeypatch):
    import huggingface_hub.constants as hf_constants
    import huggingface_hub.hf_api as hf_api_mod
    import transformers
    import transformers.utils.hub as hf_hub

    commit_sha = "0123456789abcdef0123456789abcdef01234567"
    repo_id = "org/dual-format-mistral"
    redirect_repo_id = "org/renamed-mistral"
    files = {
        path.name: path.read_bytes() for path in tokenizer_json_dir.iterdir() if path.is_file()
    }
    requests_log: list[tuple[str, str]] = []
    server_state: dict[str, Any] = {
        "gated": False,
        "commit_sha": commit_sha,
        "files": files,
        "redirect_repo_id": redirect_repo_id,
        "fail_once": set(),
    }

    class _HubHandler(BaseHTTPRequestHandler):
        def _serve(self, send_body: bool) -> None:
            requests_log.append((self.command, self.path))
            redirect_prefix = f"/{redirect_repo_id}/resolve/"
            if self.path.startswith(redirect_prefix):
                self.send_response(307)
                self.send_header(
                    "Location", f"/{repo_id}/resolve/{self.path[len(redirect_prefix) :]}"
                )
                self.end_headers()
                return
            active_files = server_state["files"]
            active_sha = server_state["commit_sha"]
            if self.path.startswith(f"/api/models/{repo_id}/"):
                entries = (
                    []
                    if "additional_chat_templates" in self.path
                    else [
                        {
                            "type": "file",
                            "path": name,
                            "size": len(data),
                            "oid": hashlib.sha256(data).hexdigest(),
                        }
                        for name, data in active_files.items()
                    ]
                )
                body = json.dumps(entries).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if send_body:
                    self.wfile.write(body)
                return
            prefix = f"/{repo_id}/resolve/main/"
            if server_state["gated"] and self.path.startswith(f"/{repo_id}/resolve/"):
                self.send_response(403)
                self.send_header("X-Error-Code", "GatedRepo")
                self.end_headers()
                return
            filename = unquote(self.path[len(prefix) :]) if self.path.startswith(prefix) else ""
            if not send_body and filename in server_state["fail_once"]:
                server_state["fail_once"].remove(filename)
                self.send_response(503)
                self.end_headers()
                return
            payload = active_files.get(filename)
            if payload is None:
                self.send_response(404)
                if self.path.startswith(prefix):
                    self.send_header("X-Repo-Commit", active_sha)
                    self.send_header("X-Error-Code", "EntryNotFound")
                self.end_headers()
                return
            etag = hashlib.sha256(payload).hexdigest()
            self.send_response(200)
            self.send_header("X-Repo-Commit", active_sha)
            self.send_header("ETag", f'"{etag}"')
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if send_body:
                self.wfile.write(payload)

        def do_HEAD(self) -> None:
            self._serve(send_body=False)

        def do_GET(self) -> None:
            self._serve(send_body=True)

        def log_message(self, format: str, *args) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _HubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(hf_constants, "ENDPOINT", base_url)
    monkeypatch.setattr(
        hf_constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        f"{base_url}/{{repo_id}}/resolve/{{revision}}/{{filename}}",
    )
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(hf_api_mod.api, "endpoint", base_url)
    monkeypatch.setattr(
        hf_hub,
        "_hf_api",
        hf_api_mod.HfApi(
            endpoint=base_url,
            library_name="transformers",
            library_version=transformers.__version__,
        ),
    )

    try:
        yield repo_id, requests_log, server_state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_transformers_tokenizer_cold_hub_cache_skips_tekken_download(
    tmp_path_factory, local_hub_server
) -> None:
    """Cold Hub loads check HF files without downloading tekken.json."""
    repo_id, requests_log, server_state = local_hub_server
    cold_cache = tmp_path_factory.mktemp("hf_cold_cache")
    cold_tok = TransformersTokenizer.from_pretrained(repo_id, cache_dir=str(cold_cache))
    assert cold_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS
    assert not any(method == "GET" and "tekken.json" in path for method, path in requests_log)

    # Transient HTTP 503 on the first HEAD for config.json recovers to HF precedence.
    retry_cache = tmp_path_factory.mktemp("hf_retry_cache")
    server_state["fail_once"].add("config.json")
    try:
        retry_tok = TransformersTokenizer.from_pretrained(repo_id, cache_dir=str(retry_cache))
        assert retry_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS
    finally:
        server_state["fail_once"].clear()

    requests_log.clear()
    forced_tok = TransformersTokenizer.from_pretrained(
        repo_id, cache_dir=str(cold_cache), force_download=True
    )
    assert forced_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS
    assert (
        sum(1 for method, path in requests_log if method == "GET" and path.endswith("/config.json"))
        == 1
    )
    assert (
        sum(
            1
            for method, path in requests_log
            if method == "GET" and path.endswith("/tokenizer.json")
        )
        == 1
    )
    assert not any(method == "GET" and "tekken.json" in path for method, path in requests_log)

    # Warm force_download=True recovers from a single 503 on tokenizer.json.
    from transformers import MistralConfig

    for extra_kwargs in ({}, {"config": MistralConfig()}):
        server_state["fail_once"].add("tokenizer.json")
        try:
            forced_retry_tok = TransformersTokenizer.from_pretrained(
                repo_id, cache_dir=str(cold_cache), force_download=True, **extra_kwargs
            )
            assert forced_retry_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS
        finally:
            server_state["fail_once"].clear()


def test_transformers_tokenizer_readonly_hub_cache_surfaces_permission_error(
    tmp_path_factory, local_hub_server, tekken_dir, mistral_common_ids, monkeypatch
) -> None:
    """Read-only cache write errors propagate instead of falling back to cached tekken.json."""
    from contextlib import contextmanager

    from huggingface_hub import hf_hub_download
    from transformers import BertConfig, EncoderDecoderConfig, MistralConfig

    repo_id, _, server_state = local_hub_server
    redirect_repo_id = server_state["redirect_repo_id"]
    ro_cache = tmp_path_factory.mktemp("hf_ro_cache")
    explicit_mistral = TransformersTokenizer.from_pretrained(
        repo_id, cache_dir=str(ro_cache), mistral_format=True
    )
    assert explicit_mistral.encode(PROMPT) == mistral_common_ids
    for filename in ("config.json", "tokenizer_config.json"):
        hf_hub_download(repo_id, filename, cache_dir=str(ro_cache))

    blobs_dir = ro_cache / "models--org--dual-format-mistral" / "blobs"
    assert blobs_dir.is_dir()

    @contextmanager
    def _readonly_blobs(target_blobs: Path):
        if os.geteuid() == 0:
            orig_open = Path.open

            def _deny_blob_write(self, mode="r", *args, **kwargs):
                if "w" in mode and target_blobs in self.parents:
                    raise PermissionError(f"Read-only cache blobs dir: {self}")
                return orig_open(self, mode, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(Path, "open", _deny_blob_write)
                yield
        else:
            target_blobs.chmod(0o555)
            try:
                yield
            finally:
                target_blobs.chmod(0o755)

    with _readonly_blobs(blobs_dir):
        with pytest.raises(OSError, match="PermissionError"):
            TransformersTokenizer.from_pretrained(repo_id, cache_dir=str(ro_cache))

    # Explicit configs must not attempt to write config.json into a read-only cache
    # that already holds tokenizer.json and tokenizer_config.json.
    explicit_ro_cache = tmp_path_factory.mktemp("hf_explicit_cfg_ro_cache")
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        hf_hub_download(repo_id, filename, cache_dir=str(explicit_ro_cache))
    explicit_blobs = explicit_ro_cache / "models--org--dual-format-mistral" / "blobs"
    with _readonly_blobs(explicit_blobs):
        for extra_kwargs in (
            {"config": BertConfig()},
            {"config": MistralConfig()},
            {"config": MistralConfig(), "fix_mistral_regex": True},
            {
                "config": EncoderDecoderConfig.from_encoder_decoder_configs(
                    MistralConfig(), BertConfig()
                )
            },
        ):
            tok = TransformersTokenizer.from_pretrained(
                repo_id, cache_dir=str(explicit_ro_cache), **extra_kwargs
            )
            assert tok.encode(HF_TOKENIZER_TEXT, add_special_tokens=False) == HF_TOKENIZER_IDS

    # Controls and gated/offline reload consistency with explicit MistralConfig:
    mistral_cache = tmp_path_factory.mktemp("hf_mistral_cfg_cache")
    mistral_tok = TransformersTokenizer.from_pretrained(
        repo_id, cache_dir=str(mistral_cache), config=MistralConfig()
    )
    assert mistral_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS

    tekken_tok = TransformersTokenizer.from_pretrained(str(tekken_dir), config=MistralConfig())
    assert tekken_tok.encode(PROMPT) == mistral_common_ids

    # Reloading the cache just populated by explicit MistralConfig (without config.json)
    # must retain HF IDs when gated or offline, both before and after tekken.json is cached.
    orig_files = dict(server_state["files"])
    orig_sha = server_state["commit_sha"]
    try:
        server_state["gated"] = True
        gated_hf_only = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(mistral_cache), config=MistralConfig()
        )
        assert gated_hf_only.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS
        server_state["gated"] = False

        dual_cached_mistral = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(mistral_cache), mistral_format=True
        )
        assert dual_cached_mistral.encode(PROMPT) == mistral_common_ids

        offline_hf = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(mistral_cache), config=MistralConfig(), local_files_only=True
        )
        assert offline_hf.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS

        server_state["gated"] = True
        gated_hf_with_tekken = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(mistral_cache), config=MistralConfig()
        )
        assert gated_hf_with_tekken.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS
        server_state["gated"] = False

        # Missing config.json on Hub must record .no_exist so later offline/gated reloads
        # keep native Tekken IDs even when both tokenizer formats are cached.
        server_state["files"] = {k: v for k, v in orig_files.items() if k != "config.json"}
        server_state["commit_sha"] = "1111111111111111111111111111111111111111"
        no_cfg_cache = tmp_path_factory.mktemp("hf_mistral_no_cfg_cache")
        for filename in ("tekken.json", "tokenizer.json", "tokenizer_config.json"):
            hf_hub_download(repo_id, filename, cache_dir=str(no_cfg_cache))
        no_cfg_tok = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(no_cfg_cache), config=MistralConfig()
        )
        assert no_cfg_tok.encode(PROMPT) == mistral_common_ids
        no_cfg_offline = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(no_cfg_cache), config=MistralConfig(), local_files_only=True
        )
        assert no_cfg_offline.encode(PROMPT) == mistral_common_ids
        server_state["gated"] = True
        no_cfg_gated = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(no_cfg_cache), config=MistralConfig()
        )
        assert no_cfg_gated.encode(PROMPT) == mistral_common_ids
        server_state["gated"] = False

        # Advancing main to Tekken-only, 307 redirect to Tekken-only, and gated warm Tekken reload.
        server_state["files"] = {k: v for k, v in orig_files.items() if k != "tokenizer.json"}
        server_state["commit_sha"] = "2222222222222222222222222222222222222222"
        advanced_tok = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(mistral_cache), config=MistralConfig()
        )
        assert advanced_tok.encode(PROMPT) == mistral_common_ids

        redirect_cache = tmp_path_factory.mktemp("hf_mistral_redirect_cache")
        redirect_tok = TransformersTokenizer.from_pretrained(
            redirect_repo_id, cache_dir=str(redirect_cache), config=MistralConfig()
        )
        assert redirect_tok.encode(PROMPT) == mistral_common_ids

        server_state["gated"] = True
        gated_warm_tok = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(mistral_cache), config=MistralConfig()
        )
        assert gated_warm_tok.encode(PROMPT) == mistral_common_ids
    finally:
        server_state["gated"] = False
        server_state["files"] = orig_files
        server_state["commit_sha"] = orig_sha


def test_transformers_tokenizer_gated_hub_repo_uses_warm_cache_and_fails_cold(
    tmp_path_factory, local_hub_server, mistral_common_ids
) -> None:
    """Gated Hub 403 responses serve a warm HF cache (matching AutoTokenizer) and fail on a cold cache."""
    repo_id, _, server_state = local_hub_server
    warm_cache = tmp_path_factory.mktemp("hf_gated_warm_cache")
    explicit_mistral = TransformersTokenizer.from_pretrained(
        repo_id, cache_dir=str(warm_cache), mistral_format=True
    )
    assert explicit_mistral.encode(PROMPT) == mistral_common_ids
    hf_tok = TransformersTokenizer.from_pretrained(repo_id, cache_dir=str(warm_cache))
    assert hf_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS

    server_state["gated"] = True
    warm_online = TransformersTokenizer.from_pretrained(repo_id, cache_dir=str(warm_cache))
    assert warm_online.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS

    offline_tok = TransformersTokenizer.from_pretrained(
        repo_id, cache_dir=str(warm_cache), local_files_only=True
    )
    assert offline_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS

    cold_cache = tmp_path_factory.mktemp("hf_gated_cold_cache")
    with pytest.raises(OSError, match="gated repo"):
        TransformersTokenizer.from_pretrained(repo_id, cache_dir=str(cold_cache))
