# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Give AIPerf's offline snapshot_download a private repo ID for precisely the original tokenizer files.

No files are downloaded, changed or written in the shared model or HF cache. The snapshot ID
below identifies this local manifest, not a purported revision of the upstream model.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

ALIAS = "local-replay/qwen-tokenizer"
DATASET = "datasets--semianalysisai--cc-traces-weka-062126-256k"
DATA_REV = "8fecd2fc56694469f758f0afbbb6335ad3043740"
FILES = {
    "chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
    "merges.txt": "c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd",
    "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    "tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
    "vocab.json": "af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42",
}
SNAPSHOT = hashlib.sha256(
    json.dumps(FILES, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()[:40]


def prepare(private_hub, tokenizer, shared_hub):
    private_hub = Path(private_hub)
    tokenizer = Path(tokenizer).resolve(strict=True)
    shared_hub = Path(shared_hub).resolve(strict=True)
    if private_hub.resolve().is_relative_to(shared_hub) or private_hub.resolve().is_relative_to(
        tokenizer
    ):
        raise ValueError("private tokenizer cache must not touch shared input")
    if {p.name for p in tokenizer.iterdir()} != set(FILES):
        raise ValueError("tokenizer input set differs")
    for n, h in FILES.items():
        p = tokenizer / n
        if p.is_symlink() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            raise ValueError("tokenizer digest differs: " + n)
    old = shared_hub / DATASET
    trace = old / "snapshots" / DATA_REV / "traces.jsonl"
    if (
        not trace.is_file()
        or trace.stat().st_size != 568864747
        or (old / "refs/main").read_text().strip() != DATA_REV
    ):
        raise ValueError("original AgentX trace not reachable at frozen revision")
    private_hub.mkdir(mode=0o700, parents=False, exist_ok=False)
    (private_hub / DATASET).symlink_to(old, target_is_directory=True)
    model = private_hub / ("models--" + ALIAS.replace("/", "--"))
    snapshot = model / "snapshots" / SNAPSHOT
    snapshot.mkdir(mode=0o700, parents=True)
    (model / "refs").mkdir(mode=0o700)
    (model / "refs/main").write_text(SNAPSHOT)
    for n in FILES:
        (snapshot / n).symlink_to(tokenizer / n)
    return snapshot


def verify(private_hub, tokenizer, shared_hub):
    # Run with the exact AIPerf interpreter and with offline/cache env established BEFORE imports.
    import socket

    def no_network(event, args):
        if event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError("network is forbidden in the offline tokenizer precheck")

    sys.addaudithook(no_network)
    import importlib.metadata as md

    from aiperf.common.tokenizer import Tokenizer
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if os.environ.get("HF_HUB_OFFLINE") != "1" or Path(os.environ["HF_HUB_CACHE"]) != Path(
        private_hub
    ):
        raise ValueError("not isolated")
    target = Path(tokenizer).resolve(strict=True)
    cache = Path(private_hub) / ("models--" + ALIAS.replace("/", "--")) / "snapshots" / SNAPSHOT
    resolved = Path(snapshot_download(ALIAS, revision="main", local_files_only=True))
    assert resolved.resolve() == cache.resolve()
    for n in FILES:
        assert (resolved / n).samefile(target / n)
    ds = Path(
        snapshot_download(
            "semianalysisai/cc-traces-weka-062126-256k",
            repo_type="dataset",
            revision="main",
            local_files_only=True,
        )
    )
    assert (ds / "traces.jsonl").samefile(
        Path(shared_hub) / DATASET / "snapshots" / DATA_REV / "traces.jsonl"
    )
    direct = AutoTokenizer.from_pretrained(
        str(target), trust_remote_code=True, local_files_only=True
    )
    via = Tokenizer.from_pretrained(
        ALIAS, trust_remote_code=True, revision="main", resolve_alias=False
    )
    cases = [
        "hello world",
        "三张卡和两张卡。",
        "def x(a):\n    return a + 1",
        "Á Å 🌊  0102",
        '{"role":"user","content":"a\\nb"}',
        "A B C D. " * 800,
    ]
    for s in cases:
        expected = direct.encode(s, add_special_tokens=False)
        actual = via.encode(s, add_special_tokens=False)
        if list(actual) != list(expected):
            raise ValueError("tokenizer ids differ from the official directory")
    assert via._tokenizer.chat_template == direct.chat_template
    return {
        "alias": ALIAS,
        "local_snapshot_manifest_id": SNAPSHOT,
        "tokenizer_sha256": FILES,
        "same_files": True,
        "equivalent_id_tests": len(cases),
        "trace_revision": DATA_REV,
        "same_trace_file": True,
        "network_forbidden": True,
        "agentx_version": md.version("agentx-harness"),
    }


if __name__ == "__main__":
    os.umask(0o077)
    action, hub, tokenizer, shared = sys.argv[1:]
    if action == "prepare":
        print(str(prepare(hub, tokenizer, shared)))
    elif action == "verify":
        print(json.dumps(verify(hub, tokenizer, shared), sort_keys=True))
    else:
        raise SystemExit("expected prepare or verify")
