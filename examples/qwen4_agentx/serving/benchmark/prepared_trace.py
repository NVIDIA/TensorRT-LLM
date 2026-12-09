# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage links to the frozen Arrow split and check the real offline AIPerf data loader.

Usage: prepared_trace.py PRIVATE_HF_DATASETS_CACHE READ_ONLY_DATASETS_ROOT
Emits aggregate JSON, never trace rows. No model, GPU or network access is needed.
"""

import hashlib
import json
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = "semianalysisai/cc-traces-weka-062126-256k"
REV = "8fecd2fc56694469f758f0afbbb6335ad3043740"
REL = Path("semianalysisai___cc-traces-weka-062126-256k") / "default" / "0.0.0" / REV
INFO_SHA = "81cfb0dc04bbd83428a7a1ab0561c2d512f0c68cdd65fd2c5e8426efa2e0ffcd"
IDS_SHA = "97861a7fc1c39408814ab7d3fa652e1735ac989373de00d885f3f3525b17bcec"
SHARDS = {
    "cc-traces-weka-062126-256k-train-00000-of-00002.arrow": 501408400,
    "cc-traces-weka-062126-256k-train-00001-of-00002.arrow": 67021400,
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def stage(private, readonly):
    source = readonly.resolve(strict=True) / REL
    require(private.is_absolute() and not private.is_symlink(), "invalid private cache")
    dst = private.resolve()
    require(
        not dst.is_relative_to(readonly.resolve()) and not readonly.resolve().is_relative_to(dst),
        "shared and private roots overlap",
    )
    require(Path(os.environ["HF_DATASETS_CACHE"]).resolve() == dst, "wrong datasets cache")
    info = (source / "dataset_info.json").read_bytes()
    require(hashlib.sha256(info).hexdigest() == INFO_SHA, "dataset info digest")
    split = json.loads(info)["splits"]["train"]
    require(split["num_examples"] == 393 and split["shard_lengths"] == [336, 57], "split shape")
    for n, size in SHARDS.items():
        f = source / n
        require(
            f.is_file() and not f.is_symlink() and f.stat().st_size == size, "source shard shape"
        )
    private.mkdir(mode=0o700, parents=False, exist_ok=True)
    require(not (private / REL.parts[0]).exists(), "private dataset already staged")
    dest = private / REL
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    (dest / "dataset_info.json").write_bytes(info)
    for n in SHARDS:
        (dest / n).symlink_to(source / n)
    return source


def verify(source):
    from importlib.metadata import version

    from aiperf.dataset.loader.semianalysis_cc_traces_weka import SemiAnalysisCCTracesWekaLoader
    from aiperf.dataset.loader.weka_trace_models import WekaTrace

    require(version("agentx-harness") == "1.0.12", "unexpected AgentX version")
    fields = SimpleNamespace(
        hf_dataset_name=REPO, hf_subset=None, hf_split="train", streaming=False, hf_revision=None
    )
    ds = SemiAnalysisCCTracesWekaLoader._load_hf_dataset(fields)
    require(
        len(ds) == 393
        and set(ds.column_names) == {"id", "models", "block_size", "hash_id_scope", "requests"},
        "loader chose a different corpus",
    )
    actual = [Path(r["filename"]) for r in ds.cache_files]
    require(
        [p.name for p in actual] == list(SHARDS)
        and all(p.samefile(source / p.name) for p in actual),
        "wrong Arrow shard or ordering",
    )
    ids = list(ds.select_columns(["id"])["id"])
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    require(len(set(ids)) == 393 and digest == IDS_SHA, "ordered trace IDs differ")
    # Exercise both ends of both Arrow shards without retaining prompts or outputs.
    for index in (0, 335, 336, 392):
        try:
            WekaTrace.model_validate(ds[index])
        except ValueError:
            raise ValueError("trace sample validation failed at row " + str(index)) from None
    return {
        "rows": len(ds),
        "mapped_original_shards": len(actual),
        "ordered_ids_sha256": digest,
        "dataset_info_sha256": INFO_SHA,
        "trace_revision": REV,
        "client_version": version("agentx-harness"),
        "validated_row_indices": [0, 335, 336, 392],
    }


def main():
    require(len(sys.argv) == 3, "expected private cache and shared datasets root")
    require(
        os.getenv("HF_HUB_OFFLINE") == "1" and os.getenv("HF_DATASETS_OFFLINE") == "1",
        "offline mode required",
    )
    network = []

    def guard(event, args):
        if event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6):
            network.append(True)
            raise RuntimeError("network disabled during trace intake")

    sys.addaudithook(guard)
    proof = verify(stage(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()))
    require(not network, "a network connection was attempted")
    print(json.dumps(dict(proof, network_attempts=0), sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    main()
