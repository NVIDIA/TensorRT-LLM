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

from mistral_common.tokens.tokenizers.mistral import (
    MistralTokenizer as MistralCommonTokenizer,  # noqa: E402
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

    with pytest.raises(RuntimeError, match="Cache tokenizer_config.json"):
        load_hf_tokenizer(repo_id, cache_dir=str(cache_dir), local_files_only=True)
    absent = repo_cache / ".no_exist" / tekken_rev
    absent.mkdir(parents=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (absent / name).touch()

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
    _assert_reads_like_mistral_common(explicit_mistral, mistral_common_ids)
    assert explicit_mistral.name_or_path == repo_id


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
        "head_status": {},
    }

    class _HubHandler(BaseHTTPRequestHandler):
        def _send_json(self, value: object, send_body: bool) -> None:
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if send_body:
                self.wfile.write(body)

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
            # The Hub resolves a branch to a commit before looking up cached files.
            model_api = f"/api/models/{repo_id}"
            if self.path.partition("?")[0] in (model_api, f"{model_api}/revision/main"):
                self._send_json({"id": repo_id, "sha": active_sha}, send_body)
                return
            if self.path.startswith(f"{model_api}/"):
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
                self._send_json(entries, send_body)
                return
            prefix = f"/{repo_id}/resolve/{active_sha}/"
            if not self.path.startswith(prefix):
                prefix = f"/{repo_id}/resolve/main/"
            if server_state["gated"] and self.path.startswith(f"/{repo_id}/resolve/"):
                self.send_response(403)
                self.send_header("X-Error-Code", "GatedRepo")
                self.end_headers()
                return
            filename = unquote(self.path[len(prefix) :]) if self.path.startswith(prefix) else ""
            if not send_body and filename in server_state["head_status"]:
                self.send_response(server_state["head_status"][filename])
                self.end_headers()
                return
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


def test_explicit_tekken_uses_only_the_requested_subfolder(tmp_path, local_hub_server):
    repo_id, requests, state = local_hub_server
    nested = json.loads(state["files"]["tekken.json"])
    nested["config"]["default_vocab_size"] = 65536
    state["files"]["nested/tekken.json"] = json.dumps(nested).encode()
    options = dict(cache_dir=tmp_path, subfolder="nested", revision=state["commit_sha"])
    online = tokenizer_factory(repo_id, mistral_format=True, force_download=True, **options)
    offline = tokenizer_factory(repo_id, tokenizer_type="mistral", local_files_only=True, **options)
    assert type(online) is type(offline) is MistralTokenizer
    assert online.vocab_size == offline.vocab_size == 65536
    assert online.encode(HF_TOKENIZER_TEXT) == offline.encode(HF_TOKENIZER_TEXT)
    assert (
        online.decode(
            online.encode(PROMPT), skip_special_tokens=True, spaces_between_special_tokens=False
        )
        == PROMPT
    )
    assert [path for method, path in requests if method == "GET"] == [
        f"/{repo_id}/resolve/{state['commit_sha']}/nested/tekken.json"
    ]


def test_transformers_tokenizer_readonly_hub_cache_surfaces_permission_error(
    tmp_path_factory,
    local_hub_server,
    tokenizer_json_dir,
    tekken_dir,
    mistral_common_ids,
    monkeypatch,
) -> None:
    """Read-only cache write errors propagate instead of falling back to cached tekken.json."""
    import pickle
    import subprocess
    import sys
    from contextlib import contextmanager

    import cloudpickle
    import huggingface_hub.constants as hf_constants
    from huggingface_hub import hf_hub_download
    from transformers import BertConfig, EncoderDecoderConfig, MistralConfig

    from tensorrt_llm.evaluate.lm_eval import _renders_chat_token_ids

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

    # A dry run can establish the online format without caching config.json.
    orig_files = dict(server_state["files"])
    orig_sha = server_state["commit_sha"]

    def _make_hub_snapshot(
        cache_name: str,
        target_repo: str = repo_id,
        *,
        cache_root: Path | None = None,
        ref: str = "main",
        commit_sha: str = orig_sha,
        subfolder: str | None = None,
        copy_names: tuple[str, ...] = (),
    ) -> tuple[Path, Path]:
        cache_root = cache_root or tmp_path_factory.mktemp(cache_name)
        repo_cache = cache_root / f"models--{target_repo.replace('/', '--')}"
        (repo_cache / "refs").mkdir(parents=True, exist_ok=True)
        (repo_cache / "refs" / ref).write_text(commit_sha)
        snap = repo_cache / "snapshots" / commit_sha
        if subfolder:
            snap = snap / subfolder
        snap.mkdir(parents=True, exist_ok=True)
        for name in copy_names:
            shutil.copy(tokenizer_json_dir / name, snap / name)
        return cache_root, snap

    try:
        # Local MistralTokenizer keeps its established positional truncation and add_special_tokens=None API.
        local_mistral = load_hf_tokenizer(str(tekken_dir))
        assert local_mistral is not None
        assert local_mistral.encode(PROMPT, True, 3) == mistral_common_ids[:3]
        assert local_mistral.encode(PROMPT, add_special_tokens=None) == mistral_common_ids
        assert local_mistral.decode(local_mistral.bos_token_id) == ""
        assert local_mistral.decode(local_mistral.bos_token_id, skip_special_tokens=False) == "<s>"

        offline_hf_only = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(mistral_cache), config=MistralConfig(), local_files_only=True
        )
        assert offline_hf_only.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS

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

        # Loading Tekken explicitly must not silently change the format of later loads.
        nested_only_cache, _ = _make_hub_snapshot(
            "hf_mistral_nested_only_cache",
            subfolder="nested",
            copy_names=("tekken.json", "tokenizer.json", "tokenizer_config.json"),
        )

        adapter_tok = None
        for target_cache, extra in (
            (mistral_cache, {}),
            (nested_only_cache, {"subfolder": "nested"}),
        ):
            common_kw = {
                "cache_dir": str(target_cache),
                "config": MistralConfig(),
                "local_files_only": True,
                **extra,
            }
            for loader in (
                TransformersTokenizer.from_pretrained,
                tokenizer_factory,
                load_hf_tokenizer,
            ):
                with pytest.raises(RuntimeError, match="Ambiguous tokenizer cache"):
                    loader(repo_id, **common_kw)
                tok = loader(repo_id, mistral_format=True, **common_kw)
                _assert_reads_like_mistral_common(tok, mistral_common_ids)
                assert tok.name_or_path == repo_id
                if adapter_tok is None:
                    adapter_tok = tok
            trunc_tok = TransformersTokenizer.from_pretrained(
                repo_id,
                mistral_format=True,
                model_max_length=3,
                truncation_side="left",
                **common_kw,
            )
            expected_left = [mistral_common_ids[0], *mistral_common_ids[-2:]]
            assert trunc_tok.encode(PROMPT, truncation=True) == expected_left
            assert trunc_tok.encode(PROMPT, max_length=3) == expected_left
            assert len(trunc_tok.encode(PROMPT, padding="max_length", max_length=8)) == 8
            assert trunc_tok.encode(PROMPT, return_tensors="pt").shape == (
                1,
                len(mistral_common_ids),
            )
            override_tok = TransformersTokenizer.from_pretrained(
                repo_id, mistral_format=False, **common_kw
            )
            assert override_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS

        assert adapter_tok is not None
        assert _renders_chat_token_ids(adapter_tok)
        chat_ids = adapter_tok.render_chat([{"role": "user", "content": "hi"}])
        assert 3 in chat_ids and 4 in chat_ids
        assert adapter_tok.describes_grammar_vocabulary
        assert (
            len(adapter_tok.xgrammar_tokenizer_info()["encoded_vocab"])
            == adapter_tok.tokenizer.n_words
        )
        assert adapter_tok.convert_tokens_to_ids("[INST]") == 3
        assert adapter_tok.encode(PROMPT, None, False) == mistral_common_ids[1:]
        assert (
            adapter_tok.encode(PROMPT, add_special_tokens=None)
            == adapter_tok.encode(PROMPT, None, None)
            == mistral_common_ids[1:]
        )
        assert adapter_tok.encode([3265, 8961]) == [1, 3265, 8961]
        assert adapter_tok.decode(adapter_tok.bos_token_id) == "<s>"
        assert adapter_tok.decode([adapter_tok.bos_token_id, 3]) == "<s>[INST]"
        assert adapter_tok.decode([adapter_tok.bos_token_id, 3], skip_special_tokens=True) == ""
        assert adapter_tok.decode([adapter_tok.bos_token_id, 3], True) == ""
        assert adapter_tok.decode(
            mistral_common_ids, clean_up_tokenization_spaces=True
        ) == adapter_tok.transformers_tokenizer.decode(
            mistral_common_ids, clean_up_tokenization_spaces=True
        )
        with pytest.raises(ValueError, match="unsupported_decode_kwarg"):
            adapter_tok.decode(mistral_common_ids, unsupported_decode_kwarg=True)
        assert adapter_tok.batch_encode_plus([PROMPT])["input_ids"] == [mistral_common_ids]
        assert adapter_tok.num_special_tokens_to_add() >= 0
        export_dir = tmp_path_factory.mktemp("hf_mistral_export")
        adapter_tok.save_pretrained(str(export_dir))
        assert (export_dir / "tekken.json").is_file()

        # Fresh-process mixed-cache worker serialization:
        # - never retains token or unpicklable config state (standard pickle succeeds),
        # - restores exact commit_sha Tekken file locally (0 HTTP requests on a network-enabled
        #   worker) even when worker refs/main advanced and config.json exists in that snapshot,
        # - preserves mode='finetuning' and runtime-mutated model_max_length / truncation_side.
        driver_cache, _ = _make_hub_snapshot(
            "hf_mistral_driver_cache",
            subfolder="nested",
            copy_names=("tekken.json", "tokenizer.json", "tokenizer_config.json"),
        )
        worker_cache, _ = _make_hub_snapshot(
            "hf_mistral_worker_cache",
            subfolder="nested",
            copy_names=("config.json", "tekken.json", "tokenizer.json", "tokenizer_config.json"),
        )
        advanced_sha = "3333333333333333333333333333333333333333"
        worker_repo = worker_cache / f"models--{repo_id.replace('/', '--')}"
        (worker_repo / "refs" / "main").write_text(advanced_sha)
        adv_snap = worker_repo / "snapshots" / advanced_sha
        adv_snap.mkdir(parents=True)
        (adv_snap / "tekken.json").write_text("{corrupt-newer-main")

        locked_cfg = MistralConfig()
        locked_cfg._non_picklable_lock = threading.Lock()
        secret_marker = "dummy-auth-token-marker"
        with monkeypatch.context() as mp:
            mp.setattr(hf_constants, "HF_HUB_OFFLINE", True)
            driver_tok = tokenizer_factory(
                repo_id,
                cache_dir=str(driver_cache),
                subfolder="nested",
                config=locked_cfg,
                mistral_format=True,
                token=secret_marker,
                mode="finetuning",
                model_max_length=6,
                truncation_side="left",
            )
        finetune_msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
        ]
        expected_finetune_ids = driver_tok.apply_chat_template(
            finetune_msgs, tokenize=True, add_generation_prompt=False, return_dict=False
        )
        expected_finetune_encode = driver_tok.encode(PROMPT)
        assert expected_finetune_encode == [*mistral_common_ids, driver_tok.eos_token_id]
        driver_tok.transformers_tokenizer.model_max_length = 3
        driver_tok.transformers_tokenizer.truncation_side = "right"
        expected_driver_trunc = driver_tok.encode(PROMPT, truncation=True)
        assert len(expected_driver_trunc) == 3
        std_pkl = pickle.dumps(driver_tok)
        cloud_pkl = cloudpickle.dumps(driver_tok)
        assert secret_marker.encode() not in std_pkl
        assert secret_marker.encode() not in cloud_pkl
        payload_path = tmp_path_factory.mktemp("hf_mistral_pkl") / "tok.pkl"
        payload_path.write_bytes(std_pkl)
        shutil.rmtree(driver_cache)

        requests_before_worker = len(local_hub_server[1])
        worker_env = {
            **os.environ,
            "HF_HUB_CACHE": str(worker_cache),
            "HF_HUB_OFFLINE": "0",
            "HF_ENDPOINT": hf_constants.ENDPOINT,
        }
        worker_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import json, pathlib, pickle, sys; "
                    "tok = pickle.loads(pathlib.Path(sys.argv[1]).read_bytes()); "
                    "msgs = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'ok'}]; "
                    "print(json.dumps({"
                    "'ids': tok.encode(sys.argv[2]), "
                    "'trunc': tok.encode(sys.argv[2], truncation=True), "
                    "'bos': tok.decode(tok.bos_token_id), "
                    "'chat': tok.apply_chat_template("
                    "msgs, tokenize=True, add_generation_prompt=False, return_dict=False), "
                    "'name': tok.name_or_path}))"
                ),
                str(payload_path),
                PROMPT,
            ],
            env=worker_env,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert len(local_hub_server[1]) == requests_before_worker
        worker_out = json.loads(worker_proc.stdout.strip().splitlines()[-1])
        assert worker_out["ids"] == expected_finetune_encode
        assert worker_out["trunc"] == expected_driver_trunc
        assert worker_out["bos"] == "<s>"
        assert worker_out["chat"] == expected_finetune_ids
        assert worker_out["name"] == repo_id

        # EncoderDecoderConfig preserves HF IDs, Hub ID across caches, and factory legacy=False default.
        enc_dec_cache_b, _ = _make_hub_snapshot(
            "hf_enc_dec_cache_b",
            copy_names=("tekken.json", "tokenizer.json", "tokenizer_config.json"),
        )
        for target_cache in (mistral_cache, enc_dec_cache_b):
            enc_dec_tok = TransformersTokenizer.from_pretrained(
                repo_id,
                cache_dir=str(target_cache),
                config=EncoderDecoderConfig.from_encoder_decoder_configs(
                    MistralConfig(), BertConfig()
                ),
                local_files_only=True,
            )
            assert (
                enc_dec_tok.encode(HF_TOKENIZER_TEXT, add_special_tokens=False) == HF_TOKENIZER_IDS
            )
            assert enc_dec_tok.name_or_path == repo_id

        import sentencepiece as spm

        llama_cache, llama_snap = _make_hub_snapshot(
            "hf_enc_dec_llama_cache", target_repo="org/enc-dec-llama"
        )
        corpus = llama_snap / "corpus.txt"
        corpus.write_text("a b\na\nb\n")
        spm.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=str(llama_snap / "tokenizer"),
            vocab_size=6,
            model_type="unigram",
            bos_id=1,
            eos_id=2,
            unk_id=0,
            pad_id=-1,
            minloglevel=2,
        )
        corpus.unlink()
        (llama_snap / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "LlamaTokenizer", "legacy": True})
        )
        shutil.copy(bundled_tekken_file(), llama_snap / "tekken.json")
        enc_dec_cfg = EncoderDecoderConfig.from_encoder_decoder_configs(
            MistralConfig(), BertConfig()
        )
        for loader in (tokenizer_factory, load_hf_tokenizer):
            llama_tok = loader(
                "org/enc-dec-llama",
                cache_dir=str(llama_cache),
                config=enc_dec_cfg,
                local_files_only=True,
                use_fast=False,
            )
            assert llama_tok is not None
            assert llama_tok.tokenizer.legacy is False

        # Non-Mistral tokenizer registered via AutoTokenizer.register rejecting legacy=False
        # must propagate its ValueError after a single call even if defined in a file named
        # tokenization_mistral_common.py.
        from transformers import AutoTokenizer, PreTrainedConfig, PreTrainedTokenizerFast
        from transformers.models.auto.tokenization_auto import (
            REGISTERED_TOKENIZER_CLASSES,
            TOKENIZER_MAPPING,
        )

        class _StrictLegacyConfig(PreTrainedConfig):
            model_type = "strict_legacy_test"

        strict_calls: list[dict[str, Any]] = []
        ns: dict[str, Any] = {
            "PreTrainedTokenizerFast": PreTrainedTokenizerFast,
            "strict_calls": strict_calls,
        }
        exec(
            compile(
                "class _StrictLegacyTokenizer(PreTrainedTokenizerFast):\n"
                "    @classmethod\n"
                "    def from_pretrained(cls, *args, **kwargs):\n"
                "        strict_calls.append(dict(model=args[0], **kwargs))\n"
                "        if 'legacy' in kwargs:\n"
                "            raise ValueError('legacy option is not supported')\n"
                "        return super().from_pretrained(*args, **kwargs)\n",
                "tokenization_mistral_common.py",
                "exec",
            ),
            ns,
        )
        strict_cls = ns["_StrictLegacyTokenizer"]
        strict_cache, strict_snap = _make_hub_snapshot(
            "hf_strict_legacy_cache",
            target_repo="org/strict-legacy",
            subfolder="nested",
            copy_names=("tekken.json", "tokenizer.json"),
        )
        (strict_snap / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "_StrictLegacyTokenizer"})
        )
        AutoTokenizer.register(_StrictLegacyConfig, tokenizer_class=strict_cls)
        try:
            with pytest.raises(ValueError, match="legacy option is not supported"):
                tokenizer_factory(
                    "org/strict-legacy",
                    cache_dir=str(strict_cache),
                    subfolder="nested",
                    config=enc_dec_cfg,
                    local_files_only=True,
                )
            assert len(strict_calls) == 1
            assert strict_calls[0]["model"] == "org/strict-legacy"
            assert strict_calls[0]["subfolder"] == "nested"
            (strict_snap / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "_StrictLegacyTokenizer",
                        "auto_map": {"AutoTokenizer": ["unused.NeverLoad", None]},
                    }
                )
            )
            registered = TransformersTokenizer.from_pretrained(
                str(strict_snap.parent),
                subfolder="nested",
                config=PreTrainedConfig(),
                trust_remote_code=True,
            )
            assert type(registered.tokenizer) is strict_cls
            assert registered.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS
            assert len(strict_calls) == 2
        finally:
            TOKENIZER_MAPPING._extra_content.pop(_StrictLegacyConfig, None)
            REGISTERED_TOKENIZER_CLASSES.pop("_StrictLegacyTokenizer", None)

        # Pinned offline loads with trusted auto_map preserve revision for repo-qualified
        # same-repo targets and repo-root bare modules under a subfolder, keep subfolder-
        # colocated bare modules working, do not inherit revision for cross-repo targets,
        # and still select Tekken when trust_remote_code=False.
        custom_repo = "org/custom-auto-map"
        other_repo = "org/other-auto-map"
        code_tpl = (
            "from transformers import PreTrainedTokenizerFast\n"
            "class CustomRevTokenizer(PreTrainedTokenizerFast):\n"
            "    REV_TAG = {tag!r}\n"
        )
        custom_cache, custom_main = _make_hub_snapshot(
            "hf_custom_auto_map_cache",
            target_repo=custom_repo,
            commit_sha="4444444444444444444444444444444444444444",
            copy_names=("tokenizer.json",),
        )
        (custom_main / "tokenization_custom_rev.py").write_text(code_tpl.format(tag="from-main"))
        _, custom_pinned = _make_hub_snapshot(
            "hf_custom_auto_map_cache",
            target_repo=custom_repo,
            cache_root=custom_cache,
            ref="pinned",
            commit_sha="5555555555555555555555555555555555555555",
            copy_names=("tekken.json", "tokenizer.json"),
        )
        (custom_pinned / "tokenization_custom_rev.py").write_text(
            code_tpl.format(tag="from-pinned")
        )
        (custom_pinned / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "auto_map": {
                        "AutoTokenizer": [
                            f"{custom_repo}--tokenization_custom_rev.CustomRevTokenizer",
                            None,
                        ]
                    }
                }
            )
        )
        _, other_snap = _make_hub_snapshot(
            "hf_custom_auto_map_cache",
            target_repo=other_repo,
            cache_root=custom_cache,
            commit_sha="6666666666666666666666666666666666666666",
        )
        (other_snap / "tokenization_other_rev.py").write_text(
            code_tpl.format(tag="from-other").replace("CustomRevTokenizer", "MistralCommonBackend")
        )
        _, custom_cross = _make_hub_snapshot(
            "hf_custom_auto_map_cache",
            target_repo=custom_repo,
            cache_root=custom_cache,
            ref="cross",
            commit_sha="7777777777777777777777777777777777777777",
            copy_names=("tekken.json", "tokenizer.json"),
        )
        (custom_cross / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "auto_map": {
                        "AutoTokenizer": [
                            f"{other_repo}--tokenization_other_rev.MistralCommonBackend",
                            None,
                        ]
                    }
                }
            )
        )
        _, custom_sub_coloc = _make_hub_snapshot(
            "hf_custom_auto_map_cache",
            target_repo=custom_repo,
            cache_root=custom_cache,
            ref="sub_coloc",
            commit_sha="8888888888888888888888888888888888888888",
            subfolder="nested",
            copy_names=("tekken.json", "tokenizer.json"),
        )
        (custom_sub_coloc / "tokenization_sub_coloc.py").write_text(
            code_tpl.format(tag="from-sub-coloc")
        )
        (custom_sub_coloc / "tokenizer_config.json").write_text(
            json.dumps(
                {"auto_map": {"AutoTokenizer": ["tokenization_sub_coloc.CustomRevTokenizer", None]}}
            )
        )
        _, custom_sub_root = _make_hub_snapshot(
            "hf_custom_auto_map_cache",
            target_repo=custom_repo,
            cache_root=custom_cache,
            ref="sub_root",
            commit_sha="9999999999999999999999999999999999999999",
            subfolder="nested",
            copy_names=("tekken.json", "tokenizer.json"),
        )
        from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers

        vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "Ġ": 4, "b": 5}
        backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.normalizer = normalizers.Lowercase()
        backend.decoder = decoders.ByteLevel()
        backend.save(str(custom_sub_root / "tokenizer.json"))
        (custom_sub_root.parent / "tokenization_sub_root.py").write_text(
            "from transformers import LlamaTokenizer\n"
            "class CustomRevTokenizer(LlamaTokenizer):\n"
            "    REV_TAG = 'from-sub-root'\n"
            "    def __init__(self, **kwargs):\n"
            "        assert kwargs['tokenizer_file']\n"
            "        if kwargs.pop('merge_ab', False):\n"
            "            kwargs['vocab']['ab'] = 6\n"
            "            kwargs['merges'].append(('a', 'b'))\n"
            "        super().__init__(**kwargs)\n"
            "        self.pretokenizer = type(self.backend_tokenizer.pre_tokenizer).__name__\n"
            "        assert self.pretokenizer == 'ByteLevel'\n"
        )
        (custom_sub_root / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "auto_map": {
                        "AutoTokenizer": ["tokenization_sub_root.CustomRevTokenizer", None]
                    },
                    "add_prefix_space": False,
                }
            )
        )
        _, custom_code_rev = _make_hub_snapshot(
            "hf_custom_auto_map_cache",
            target_repo=custom_repo,
            cache_root=custom_cache,
            ref="code_rev",
            commit_sha="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        )
        (custom_code_rev / "tokenization_sub_coloc.py").write_text(
            code_tpl.format(tag="from-code-rev")
        )

        @contextmanager
        def _isolated_hf_modules_cache():
            import importlib

            import transformers.dynamic_module_utils as dyn_utils
            import transformers.utils as tf_utils

            from tensorrt_llm._torch import model_config as model_config_mod

            cache_str = str(tmp_path_factory.mktemp("hf_modules_cache"))
            orig_hf_cache = str(tf_utils.HF_MODULES_CACHE)
            saved_modules = {
                name: sys.modules.pop(name)
                for name in list(sys.modules)
                if name == "transformers_modules" or name.startswith("transformers_modules.")
            }
            was_registered = "transformers_modules" in cloudpickle.list_registry_pickle_by_value()
            try:
                with monkeypatch.context() as mp:
                    mp.setattr(model_config_mod, "HF_MODULES_CACHE", cache_str)
                    mp.setattr(tf_utils, "HF_MODULES_CACHE", cache_str)
                    mp.setattr(dyn_utils, "HF_MODULES_CACHE", cache_str)
                    mp.setattr(
                        sys,
                        "path",
                        [
                            cache_str,
                            *[e for e in sys.path if e not in (cache_str, orig_hf_cache)],
                        ],
                    )
                    mp.setattr(sys, "path_importer_cache", {})
                    yield
            finally:
                if not was_registered and "transformers_modules" in sys.modules:
                    try:
                        cloudpickle.unregister_pickle_by_value(sys.modules["transformers_modules"])
                    except ValueError:
                        pass
                for name in list(sys.modules):
                    if name == "transformers_modules" or name.startswith("transformers_modules."):
                        sys.modules.pop(name, None)
                sys.modules.update(saved_modules)
                importlib.invalidate_caches()

        with _isolated_hf_modules_cache():
            # The dynamic loader must fetch relative imports from the same directory.
            server_state["files"] = {
                "nested/tokenizer.json": orig_files["tokenizer.json"],
                "nested/tokenizer_config.json": json.dumps(
                    {"auto_map": {"AutoTokenizer": ["custom.NestedTokenizer", None]}}
                ).encode(),
                "nested/custom.py": (
                    b"from transformers import PreTrainedTokenizerFast\n"
                    b"from .helper import TAG\n"
                    b"class NestedTokenizer(PreTrainedTokenizerFast):\n"
                    b"    REV_TAG = TAG\n"
                ),
                "nested/helper.py": b"TAG = 'nested'\n",
            }
            options = dict(
                subfolder="nested",
                config=MistralConfig(),
                revision=orig_sha,
                cache_dir=tmp_path_factory.mktemp("nested_code"),
                trust_remote_code=True,
            )
            try:
                nested = tokenizer_factory(repo_id, **options)
                assert nested.tokenizer.REV_TAG == "nested"
                assert nested.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS
                offline = tokenizer_factory(repo_id, local_files_only=True, **options)
                assert offline.tokenizer.REV_TAG == "nested"
                server_state["files"]["custom.py"] = b"from .layer_types import TAG\n"
                with pytest.raises(ImportError, match="layer_types"):
                    load_hf_tokenizer(
                        repo_id, **dict(options, cache_dir=tmp_path_factory.mktemp("root_code"))
                    )
            finally:
                server_state["files"] = orig_files

            for rev, extra_kw, expected_tag in (
                ("pinned", {}, "from-pinned"),
                ("sub_coloc", {"subfolder": "nested"}, "from-sub-coloc"),
                (
                    "sub_coloc",
                    {"subfolder": "nested", "code_revision": "code_rev"},
                    "from-code-rev",
                ),
                ("sub_root", {"subfolder": "nested"}, "from-sub-root"),
            ):
                for loader in (
                    TransformersTokenizer.from_pretrained,
                    tokenizer_factory,
                    load_hf_tokenizer,
                ):
                    loaded = loader(
                        custom_repo,
                        cache_dir=str(custom_cache),
                        revision=rev,
                        config=MistralConfig(),
                        trust_remote_code=True,
                        local_files_only=True,
                        **extra_kw,
                    )
                    assert loaded is not None
                    assert loaded.tokenizer.REV_TAG == expected_tag
                    assert loaded.name_or_path == custom_repo
                    if rev == "sub_root":
                        assert loaded.tokenizer.pretokenizer == "ByteLevel"
                        assert loaded.encode("A b", add_special_tokens=False) == [3, 4, 5]
                        assert loaded.decode([3, 4, 5]) == "a b"
            alternate = tmp_path_factory.mktemp("hf_alternate_byte_level") / "tokenizer.json"
            custom_backend = Tokenizer(models.BPE(vocab={**vocab, "a": 5, "b": 3}, merges=[]))
            custom_backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            custom_backend.save(str(alternate))
            custom_tok = tokenizer_factory(
                custom_repo,
                cache_dir=str(custom_cache),
                revision="sub_root",
                subfolder="nested",
                config=MistralConfig(),
                tokenizer_file=str(alternate),
                merge_ab=True,
                local_files_only=True,
            )
            assert custom_tok.encode("a b", add_special_tokens=False) == [5, 4, 3]
            assert custom_tok.encode("ab", add_special_tokens=False) == [6]
            export = tmp_path_factory.mktemp("hf_export_byte_level")
            loaded.save_pretrained(str(export))
            restored = tokenizer_factory(str(export), config=MistralConfig())
            assert restored.tokenizer.REV_TAG == "from-sub-root"
            assert restored.encode("A b", add_special_tokens=False) == [3, 4, 5]
            assert restored.decode([3, 4, 5]) == "a b"
            with pytest.raises(OSError):
                TransformersTokenizer.from_pretrained(
                    custom_repo,
                    cache_dir=str(custom_cache),
                    revision="sub_coloc",
                    subfolder="nested",
                    code_revision="missing_code_rev",
                    config=MistralConfig(),
                    trust_remote_code=True,
                    local_files_only=True,
                )
            untrusted_tok = TransformersTokenizer.from_pretrained(
                custom_repo,
                cache_dir=str(custom_cache),
                revision="pinned",
                config=MistralConfig(),
                trust_remote_code=False,
                mistral_format=True,
                local_files_only=True,
            )
            assert untrusted_tok.encode(PROMPT) == mistral_common_ids
            cross_tok = TransformersTokenizer.from_pretrained(
                custom_repo,
                cache_dir=str(custom_cache),
                revision="cross",
                config=MistralConfig(),
                trust_remote_code=True,
                local_files_only=True,
            )
            assert type(cross_tok) is TransformersTokenizer
            assert cross_tok.tokenizer.REV_TAG == "from-other"
            assert cross_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS

        with pytest.raises(OSError, match="force_download"):
            TransformersTokenizer.from_pretrained(
                repo_id,
                cache_dir=str(mistral_cache),
                config=MistralConfig(),
                force_download=True,
                local_files_only=True,
            )

        # Explicit legacy=True must still be rejected rather than silently retried.
        with pytest.raises(ValueError, match="legacy"):
            TransformersTokenizer.from_pretrained(
                repo_id,
                cache_dir=str(mistral_cache),
                config=MistralConfig(),
                local_files_only=True,
                mistral_format=True,
                legacy=True,
            )

        # Non-Mistral BERT cache with an adjacent tekken.json must keep WordPiece when config is None.
        bert_cache, bert_snap = _make_hub_snapshot(
            "hf_bert_with_tekken_cache", target_repo="org/bert-with-tekken"
        )
        (bert_snap / "config.json").write_text(json.dumps({"model_type": "bert"}))
        (bert_snap / "vocab.txt").write_text(
            "\n".join(
                [
                    "[PAD]",
                    "[UNK]",
                    "[CLS]",
                    "[SEP]",
                    "[MASK]",
                    "the",
                    "capital",
                    "of",
                    "france",
                    "is",
                ]
            )
            + "\n"
        )
        (bert_snap / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "BertTokenizer"})
        )
        shutil.copy(bundled_tekken_file(), bert_snap / "tekken.json")
        for loader in (TransformersTokenizer.from_pretrained, tokenizer_factory):
            bert_tok = loader(
                "org/bert-with-tekken", cache_dir=str(bert_cache), local_files_only=True
            )
            assert bert_tok.encode(HF_TOKENIZER_TEXT) == [2, 5, 6, 7, 8, 9, 3]

        # A cached negative config lookup must preserve the named HF provider.
        (bert_snap / "config.json").unlink()
        missing = bert_snap.parents[1] / ".no_exist" / orig_sha
        missing.mkdir(parents=True)
        (missing / "config.json").touch()
        for name in ("BertTokenizer", "RobertaTokenizer"):
            (bert_snap / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": name}))
            if name == "BertTokenizer":
                tok = tokenizer_factory(
                    "org/bert-with-tekken", cache_dir=str(bert_cache), local_files_only=True
                )
                assert tok.encode(HF_TOKENIZER_TEXT) == [2, 5, 6, 7, 8, 9, 3]
                (bert_snap / "vocab.txt").unlink()
            with pytest.raises(RuntimeError, match="Incomplete tokenizer cache"):
                tokenizer_factory(
                    "org/bert-with-tekken", cache_dir=str(bert_cache), local_files_only=True
                )

        # HF_HUB_OFFLINE=1 with a corrupt tekken.json must not switch load_hf_tokenizer to HF on retry.
        corrupt_cache, corrupt_snap = _make_hub_snapshot(
            "hf_corrupt_tekken_cache",
            copy_names=("tokenizer.json", "tokenizer_config.json"),
        )
        (corrupt_snap / "tekken.json").write_text("{truncated")
        with monkeypatch.context() as mp:
            mp.setattr(hf_constants, "HF_HUB_OFFLINE", True)
            assert (
                load_hf_tokenizer(
                    repo_id,
                    cache_dir=str(corrupt_cache),
                    config=MistralConfig(),
                    mistral_format=True,
                )
                is None
            )

        server_state["gated"] = True
        gated_hf_with_tekken = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(mistral_cache), config=MistralConfig()
        )
        assert gated_hf_with_tekken.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS

        # The gated retry must not infer the format of a mixed, incomplete cache.
        gated_retry_cache, _ = _make_hub_snapshot(
            "hf_gated_retry_cache",
            copy_names=("tekken.json", "tokenizer.json", "tokenizer_config.json"),
        )
        with pytest.raises(RuntimeError, match="Ambiguous tokenizer cache"):
            load_hf_tokenizer(repo_id, cache_dir=str(gated_retry_cache), config=MistralConfig())
        gated_retry_tok = load_hf_tokenizer(
            repo_id, cache_dir=str(gated_retry_cache), config=MistralConfig(), mistral_format=False
        )
        assert gated_retry_tok is not None
        assert gated_retry_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS
        server_state["gated"] = False

        server_state["head_status"] = {"config.json": 405}
        online_405_tok = TransformersTokenizer.from_pretrained(
            repo_id, cache_dir=str(mistral_cache), config=MistralConfig(), force_download=True
        )
        assert online_405_tok.encode(HF_TOKENIZER_TEXT) == HF_TOKENIZER_IDS
        server_state["head_status"] = {}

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
        server_state["head_status"] = {}
        server_state["files"] = orig_files
        server_state["commit_sha"] = orig_sha


def test_transformers_tokenizer_gated_hub_repo_uses_warm_cache_and_fails_cold(
    tmp_path_factory, local_hub_server, mistral_common_ids
) -> None:
    """Gated Hub 403 responses serve a warm HF cache (matching AutoTokenizer) and fail on a cold cache."""
    repo_id, _, server_state = local_hub_server
    warm_cache = tmp_path_factory.mktemp("hf_gated_warm_cache")
    explicit_mistral = tokenizer_factory(repo_id, cache_dir=str(warm_cache), mistral_format=True)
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
