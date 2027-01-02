# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A native header from a different project keeps its own name in the wheel attribution scan.

The wheel build makes ``ATTRIBUTIONS.md`` from the headers that the native build reads. Its
dependency scan (``scripts/attribution/scan``) gives each header a dependency name and ignores
the headers with the name ``tensorrt-llm``. ``scripts/attribution/scan/metadata/tensorrt-llm.yml``
gives that name to the Modeling V2 source directories of the LLM models and of VisualGen. Thus a
header in these directories that comes from a different project must have a scan entry of its
own. The attribution database (``scripts/attribution/data``) must have a record for that entry.
If not, the notices of that project are not in the wheel.

The build step prints no message for a header that the scan ignores, so this file is the only
check of these headers. ``scripts/attribution/scan/metadata/README.md`` ("Limits of the check")
lists the headers that this file does not find.

These checks read the checkout and the scan modules only, so they run on any CPU machine. This
file sits directly under ``tests/unittest/_torch/modeling_v2/`` so CI keeps it for every
modeling_v2 change. The VisualGen rule of the change-based test selection
(``jenkins/scripts/cbts/cbts/rules/visual_gen.py``) keeps it for a change to a VisualGen native
header.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
import yaml

__extra_import_path__ = ["~/scripts/attribution/scan"]
# Pre-import scan helpers in dependency order; __extra_import_path__ is file-scoped.
import _constants  # noqa: F401
import _package_resolvers  # noqa: F401
from _pattern_matcher import PatternMatcher, pattern_files, read_pattern_entries
from identify_build_inputs import HEADER_EXTENSIONS
from map_dependencies import IGNORED_DEPS, filter_ignored_deps

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[4]
_METADATA_DIR = _REPO / "scripts/attribution/scan/metadata"
_ATTRIBUTION_DATA = _REPO / "scripts/attribution/data"
_FIRST_PARTY = "tensorrt-llm"

_MODELS = "tensorrt_llm/_torch/modeling_v2/models"
_M3 = f"{_MODELS}/minimax_m3"
_QWEN_TP1_CSRC = f"{_MODELS}/qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp1/csrc"
# Headers in the first-party directories that have a mark of a different project.
# Each entry is a path in the repository and the dependency name that the scan must give.
# _third_party_marks gives the lines that are a mark.
_MARKED_HEADERS = [
    (f"{_M3}/csrc/msa_vllm_topk/m3_topk.cuh", "msa-vllm"),
    (f"{_M3}/csrc/msa_vllm_topk/topk_select.cuh", "msa-vllm"),
    *[
        (f"{_M3}/minimax_m3_1_flash_nvfp4__sm_103__{target}/csrc/attnMsaTopk/{name}", "msa-v1")
        for target in ("dep", "tp4", "tp8")
        for name in ("m3_topk.cuh", "topk_select.cuh")
    ],
    (f"{_QWEN_TP1_CSRC}/marlin/marlin.cuh", "marlin"),
    (f"{_QWEN_TP1_CSRC}/marlin/marlinNvfp4.h", "marlin"),
    (f"{_QWEN_TP1_CSRC}/marlin/marlinNvfp4Template.h", "marlin"),
    (
        f"{_MODELS}/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/csrc/glmNoAuxTcFp4Quant.h",
        "fastertransformer",
    ),
    *[
        (f"{_MODELS}/deepseek_v41/csrc/{name}", "flashmla-csa2")
        for name in ("csa2SparseDecodeScKernel.cuh", "csa2SparseDecodeScUtils.cuh")
    ],
]
# Headers in the first-party directories with code of a different project and no mark.
# They have MXFP8 quantize PTX of FlashInfer, lines of a vLLM kernel, and the tuple
# implementation of GNU libstdc++.
_UNMARKED_HEADERS = [
    (f"{_M3}/csrc/m3/mcAllreduceUtils.cuh", "flashinfer-quantization"),
    (f"{_M3}/csrc/m31/idxkNvfp4Quant.cuh", "vllm-minimax-m3"),
    (f"{_QWEN_TP1_CSRC}/xqa/mha_stdheaders.cuh", "libstdc++"),
]
_VENDORED_HEADERS = [*_MARKED_HEADERS, *_UNMARKED_HEADERS]
_VENDORED_DEPENDENCIES = sorted({dependency for _, dependency in _VENDORED_HEADERS})
_FIRST_PARTY_HEADER = f"{_M3}/csrc/m31/depVllmTopk.h"
# Headers that the mark check or the content check of this file reports, and that are
# TensorRT-LLM code. Each entry is a path in the repository, the reason, and the reported lines
# that the review accepted. A reported line is a mark, or "record of <name>" for content that
# the attribution database gives to <name>. Examples are a header that only tells about a
# different project, and a TensorRT-LLM file that a different project also ships.
_REVIEWED_HEADERS: dict[str, tuple[str, tuple[str, ...]]] = {}

# Names of projects that a line about the source of code can name.
# Add a name when code of that project comes into the repository.
_PROJECT_NAMES = (
    "abseil",
    "baseten",
    "boost",
    "cccl",
    "cppreference",
    "cub",
    "cutlass",
    "deepep",
    "deepgemm",
    "eigen",
    "fastertransformer",
    "flash-attention",
    "flashattention",
    "flashinfer",
    "flashmla",
    "folly",
    "ggml",
    "libc++",
    "libstdc++",
    "llama.cpp",
    "llvm",
    "marlin",
    "msa",
    "nanobind",
    "nccl",
    "pcg",
    "pybind11",
    "pytorch",
    "sglang",
    "stackoverflow",
    "thrust",
    "transformers",
    "triton",
    "vllm",
    "xformers",
    "xgrammar",
)
# License identifiers of NVIDIA code in this repository, in lower case.
_NVIDIA_LICENSE_IDS = frozenset(
    {
        "apache-2.0",
        "licenseref-nvidiaproprietary",
        "nvidia tensorrt source code license agreement",
    }
)

# The start of a copyright notice. A sentence about a copyright has the word in lower case.
# Thus the lower-case word starts a notice only before a copyright sign or a year.
_NOTICE_RE = re.compile(
    r"SPDX-FileCopyrightText:|(?<![A-Za-z])(?:Copyright|COPYRIGHT)(?![a-z])"
    r"|(?<![A-Za-z])copyright(?=\s*(?:\([cC]\)|©|(?:19|20)\d{2}))"
)
# The text between the start of a notice and the name of the holder.
_NOTICE_LEAD_RE = re.compile(r"^(?:\s|\(c\)|©|(?:19|20)\d{2}|[-–,:.]|by\b)+", re.IGNORECASE)
# A copyright sign or a year in that text shows a notice, not a sentence.
_NOTICE_SIGN_RE = re.compile(r"\(c\)|©|(?:19|20)\d{2}", re.IGNORECASE)
# The name of the holder ends before these words.
_NOTICE_END_RE = re.compile(r"SPDX-License-Identifier|Licensed\s+under", re.IGNORECASE)
# A word of a holder name starts with a letter of any script.
_WORD_RE = re.compile(r"[^\W\d_][\w+-]*")
# First words after "Copyright" that show a sentence, if no copyright sign or year is before them.
_SENTENCE_WORDS = frozenset(
    "and are for header headers holder holders in information is law line lines notice notices "
    "of on or owner owners statement statements text to year years".split()
)
_NVIDIA_NOTICE_WORDS = frozenset(
    "affiliates all and corp corporation inc its licensors nvidia or reserved rights the".split()
)
_SPDX_LICENSE_RE = re.compile(r"SPDX-License-Identifier:\s*(.*?)\s*(?:\*/)?\s*$")
_VENDORED_FROM_RE = re.compile(
    r"\bvendored\s+from\b(?!\s+(?:the\s+)?TensorRT-LLM(?![\w-]))", re.IGNORECASE
)
# An origin phrase can have one word between its two words, such as "copied verbatim from".
_ORIGIN_RE = re.compile(
    r"\b(?:(?:adapted|adopted|copied|ported|derived|taken|forked|modified|borrowed|vendored)"
    r"(?:\s+\w+)?\s+from|(?:copy|port|fork)\s+of)\b",
    re.IGNORECASE,
)
# These phrases are also in sentences about TensorRT-LLM code. They are a mark only with a URL.
_ORIGIN_WITH_URL_RE = re.compile(r"\b(?:based\s+on|inspired\s+by)\b", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
# URLs that do not show a different project: this repository and the Apache license text.
_IGNORED_URL_RE = re.compile(
    r"github\.com/NVIDIA/TensorRT-LLM(?![\w-])|apache\.org/licenses/", re.IGNORECASE
)
_PROJECT_RE = re.compile(
    r"(?<![a-z0-9_])(?:" + "|".join(re.escape(name) for name in _PROJECT_NAMES) + r")(?![a-z0-9_])"
)
_FETCHED_REPOSITORY_RE = re.compile(r"([^/:]+/[^/]+?)(?:\.git)?/?$")
_VENDORED_AT_COMMIT_RE = re.compile(r"\bcommit\s+([0-9a-f]{40})\b")

_HOW_TO_ADD_AN_ENTRY = (
    "If the header has code of a different project, give it a pattern entry with the name of "
    "that project and a version (scripts/attribution/scan/metadata/README.md). "
    "Add a record and a file mapping with 'trtllm-sbom import' and 'trtllm-sbom map-files' "
    "(scripts/attribution/README.md). "
    "Add the header to _MARKED_HEADERS or _UNMARKED_HEADERS in this file."
)
_HOW_TO_KEEP_FIRST_PARTY = (
    "If the header is TensorRT-LLM code, add it to _REVIEWED_HEADERS in this file with the "
    "reason and the reported lines."
)


@pytest.fixture(scope="module")
def matcher() -> PatternMatcher:
    return PatternMatcher(_METADATA_DIR)


def _scan_path(relative_path: str) -> str:
    """Return a build-input path for a repository file, in the form that the scan tests use."""
    return f"/work/{_REPO.name}/{relative_path}"


def _scan_name(matcher: PatternMatcher, relative_path: str) -> str | None:
    mapping = matcher.match(_scan_path(relative_path))
    return mapping.dependency if mapping is not None else None


def _scan_version(matcher: PatternMatcher, dependency: str) -> str:
    """Return the version that the scan reports for the vendored headers of *dependency*."""
    versions = set()
    for header, header_dependency in _VENDORED_HEADERS:
        if header_dependency == dependency:
            mapping = matcher.match(_scan_path(header))
            versions.add(mapping.version if mapping is not None else "")
    assert len(versions) == 1 and "" not in versions, (
        f"The scan must report one version for the headers of '{dependency}'. It reports "
        f"{sorted(versions)}. Give the pattern entry of '{dependency}' a 'version' key "
        "(scripts/attribution/scan/metadata/README.md, 'Version of an entry')."
    )
    return versions.pop()


def _read_header(relative_path: str) -> str:
    return (_REPO / relative_path).read_text(encoding="utf-8", errors="ignore")


def _first_party_directories() -> list[tuple[str, str]]:
    """Return each ignored dependency name of the pattern files with a directory that it gets."""
    return [
        (entry["name"], directory)
        for pattern_file in pattern_files(_METADATA_DIR)
        for entry in read_pattern_entries(pattern_file)
        if entry.get("name") in IGNORED_DEPS
        for directory in entry.get("directory_matches", [])
    ]


@pytest.fixture(scope="module")
def first_party_headers() -> list[str]:
    """Return the repository paths of the headers below the first-party directories."""
    directories = _first_party_directories()
    assert directories, "No pattern file gives a directory to an ignored dependency name."
    headers = []
    for name, directory in directories:
        if not (_REPO / directory).is_dir():
            # A directory of glibc, gcc or linux is in the build image, not in the repository.
            assert name != _FIRST_PARTY, (
                f"{directory} of the pattern entry '{_FIRST_PARTY}' is not a directory of the "
                "repository."
            )
            continue
        headers.extend(
            path.relative_to(_REPO).as_posix()
            for path in sorted((_REPO / directory).rglob("*"))
            if path.suffix.lower() in HEADER_EXTENSIONS and path.is_file()
        )
    return headers


@pytest.fixture(scope="module")
def fetched_repositories(matcher: PatternMatcher) -> set[str]:
    """Return the lower-case ``owner/repository`` names of the fetched dependencies."""
    repositories = set()
    for dependency in matcher.fetch_content.values():
        match = _FETCHED_REPOSITORY_RE.search(dependency.get("git_repository", ""))
        if match:
            repositories.add(match.group(1).lower())
    return repositories


def _names_other_holder(notice: str) -> bool:
    """Tell if the text after the start of a copyright notice names a holder other than NVIDIA."""
    notice = _NOTICE_END_RE.split(notice, maxsplit=1)[0]
    lead = _NOTICE_LEAD_RE.match(notice)
    lead_text = lead.group(0) if lead else ""
    words = [word.lower() for word in _WORD_RE.findall(notice[len(lead_text) :])]
    if not words:
        return False
    if words[0] in _SENTENCE_WORDS and not _NOTICE_SIGN_RE.search(lead_text):
        return False
    return any(word not in _NVIDIA_NOTICE_WORDS for word in words)


def _third_party_marks(text: str, fetched_repositories: set[str]) -> list[str]:
    """Return the lines of *text* that say the file comes from a different project.

    A mark is one of these lines:
    - A copyright line or an SPDX-FileCopyrightText line that names a holder other than NVIDIA.
    - An SPDX-License-Identifier line with a license that is not in _NVIDIA_LICENSE_IDS.
    - A line with the words "vendored from" and a source that is not TensorRT-LLM.
    - A line with an origin phrase (_ORIGIN_RE, _ORIGIN_WITH_URL_RE) and a URL that is not in
      _IGNORED_URL_RE. The URL can also be on the next line.
    - A line with an origin phrase of _ORIGIN_RE and a name of _PROJECT_NAMES.
    - A line with an origin phrase of _ORIGIN_RE and the name of a fetched repository.
    """
    marks = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        lowered = line.lower()
        starts = list(_NOTICE_RE.finditer(line))
        ends = [*(match.start() for match in starts[1:]), len(line)]
        notices = [line[match.end() : end] for match, end in zip(starts, ends)]
        license_id = _SPDX_LICENSE_RE.search(line)
        is_mark = (
            any(_names_other_holder(notice) for notice in notices)
            or (
                license_id is not None
                and license_id.group(1).strip("()").lower() not in _NVIDIA_LICENSE_IDS
            )
            or bool(_VENDORED_FROM_RE.search(line))
        )
        is_origin = bool(_ORIGIN_RE.search(line))
        if not is_mark and (is_origin or _ORIGIN_WITH_URL_RE.search(line)):
            next_line = lines[index + 1] if index + 1 < len(lines) else ""
            urls = _URL_RE.findall(line) + _URL_RE.findall(next_line)
            is_mark = any(not _IGNORED_URL_RE.search(url) for url in urls) or (
                is_origin
                and (
                    bool(_PROJECT_RE.search(lowered))
                    or any(repository in lowered for repository in fetched_repositories)
                )
            )
        if is_mark:
            marks.append(line.strip())
    return marks


@pytest.fixture(scope="module")
def names_of_checksums() -> dict[str, set[str]]:
    """Return the dependency names that the attribution database gives to each file checksum."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    with open(_ATTRIBUTION_DATA / "files_to_dependency.yml") as f:
        file_mappings = yaml.load(f, Loader=loader)
    names: dict[str, set[str]] = {}
    for key, checksums in file_mappings.items():
        for checksum in checksums:
            names.setdefault(checksum, set()).add(key.split("/")[0])
    return names


def _scan_ignores(matcher: PatternMatcher, header: str) -> bool:
    return _scan_name(matcher, header) in IGNORED_DEPS


def _hidden_records(
    matcher: PatternMatcher, header: str, names_of_checksums: dict[str, set[str]]
) -> list[str]:
    """Return a line for each database name of the content of a header with a different scan name."""
    checksum = hashlib.blake2b((_REPO / header).read_bytes(), digest_size=16).hexdigest()
    names = names_of_checksums.get(checksum, set())
    if _scan_name(matcher, header) in names:
        return []
    return [f"record of {name}" for name in sorted(names)]


def _accepted_lines(header: str) -> tuple[str, ...]:
    """Return the reported lines of a header that a review accepted."""
    return _REVIEWED_HEADERS.get(header, ("", ()))[1]


_NVIDIA_NOTICE = "Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
_EXAMPLE_REPOSITORIES = {"example-owner/example-project"}


@pytest.mark.parametrize(
    "text",
    [
        "// SPDX-FileCopyrightText: Copyright contributors to the vLLM project",
        "// SPDX-FileCopyrightText: 2024 The FlashInfer team",
        "// Copyright 2019 The TensorFlow Authors. All Rights Reserved.",
        "// Copyright The OpenTelemetry Authors",
        " * Copyright Elias Frantar",
        " * Copyright (c) 2021, NAVER Corp.  Authored by CLOVA.",
        " * Copyright (c) 2024 NVIDIA CORPORATION and Example Inc.",
        f" * {_NVIDIA_NOTICE} Copyright (c) 2023 Example Inc.",
        "// copyright (c) 2015 Example Inc.",
        "// Copyright (c) 2023-2026 by FlashInfer team, licensed under the Apache License.",
        "// SPDX-License-Identifier: MIT",
        " * SPDX-License-Identifier: BSD-3-Clause */",
        "// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
        "// Vendored from example-owner/example-project at commit 0123456",
        "// Adapted from https://github.com/example-owner/example-project",
        "// Copied verbatim from the reference kernel:\n// https://github.com/example-owner/x",
        "// Modified from https://github.com/example-owner/example-project/blob/main/k.cu",
        "// Based on https://stackoverflow.com/questions/1",
        "// Ported from SGLang's eagle_utils.cu",
        "// A port of the top-k of Example-Owner/Example-Project.",
        "// Copyright 2019 LINE Corporation",
        "// COPYRIGHT (C) 2015 EXAMPLE INC.",
        "// copyright (C) 2015 Example Inc.",
        "// Copyright (c) 2024 北京稀宇科技有限公司",
        "// Adopted from https://github.com/example-owner/example-project",
        "// Derived from https://github.com/example-owner/example-project",
        "// Taken from https://github.com/example-owner/example-project",
        "// Forked from https://github.com/example-owner/example-project",
        "// Borrowed from https://github.com/example-owner/example-project",
        "// Vendored verbatim from https://github.com/example-owner/example-project",
        "// A fork of https://github.com/example-owner/example-project",
        "// Inspired by https://github.com/example-owner/example-project",
        "// Adapted from https://github.com/NVIDIA/TensorRT-LLM-fork/blob/main/k.h",
        "// Vendored from TensorRT-LLM-contrib",
    ],
)
def test_third_party_marks_finds_a_mark(text: str) -> None:
    assert _third_party_marks(text, _EXAMPLE_REPOSITORIES)


@pytest.mark.parametrize(
    "text",
    [
        f"// SPDX-FileCopyrightText: {_NVIDIA_NOTICE}",
        f" * SPDX-FileCopyrightText: {_NVIDIA_NOTICE} SPDX-License-Identifier: Apache-2.0",
        " * Copyright (c) 2019-2024, NVIDIA CORPORATION.  All rights reserved.",
        " * Copyright (c) 2025 the NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "// Copyright (c) 2024, NVIDIA CORPORATION and/or its affiliates. All rights reserved.",
        "// Copyright 2024 NVIDIA Corporation. Licensed under the Apache License, Version 2.0",
        "/* SPDX-License-Identifier: Apache-2.0 */",
        "// SPDX-License-Identifier: apache-2.0",
        "// SPDX-License-Identifier: LicenseRef-NvidiaProprietary",
        "// This comment keeps the copyright notices of the two files.",
        "// Copyright notices of the two files are equal.",
        "// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS",
        "// You may obtain a copy of the License at\n//     http://www.apache.org/licenses/LICENSE-2.0",
        "// The target's copy of TensorRT-LLM's cpp/kernels/xqa/utils.cuh.",
        "// Vendored from TensorRT-LLM's cpp/kernels/xqa.",
        "// The block size is derived from COMPRESS_RATIO.",
        "// Based on the layout of the tp4 target.",
        "// Inspired by vLLM's moe_align_kernel.",
        "// Rows adopted from the host.",
        "// SPDX-License-Identifier: (Apache-2.0)",
        "// SPDX-License-Identifier: NVIDIA TensorRT Source Code License Agreement",
        "// Copyright 2024 NVIDIA Corporation, licensed under the Apache License.",
        "// Vendored from the TensorRT-LLM tree.",
        "// Vendored verbatim from TensorRT-LLM's cpp/kernels/xqa.",
        "// Adapted from https://github.com/NVIDIA/TensorRT-LLM.git",
        "// Adapted from https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/kernels/xqa/utils.cuh",
    ],
)
def test_third_party_marks_ignores_a_first_party_line(text: str) -> None:
    assert not _third_party_marks(text, _EXAMPLE_REPOSITORIES)


@pytest.mark.parametrize(
    ("header", "dependency"),
    _VENDORED_HEADERS,
    ids=[header.removeprefix(f"{_MODELS}/") for header, _ in _VENDORED_HEADERS],
)
def test_vendored_header_keeps_its_dependency(
    matcher: PatternMatcher, header: str, dependency: str
) -> None:
    assert (_REPO / header).is_file(), (
        f"{header} is not in the repository. Update the list of vendored headers in this file "
        "and the pattern file of the project."
    )
    assert _scan_name(matcher, header) == dependency, (
        f"The scan does not give {header} the name '{dependency}'. Examine the pattern entry "
        f"'{dependency}' in scripts/attribution/scan/metadata/."
    )


def test_filter_ignored_deps_retains_vendored_headers(matcher: PatternMatcher) -> None:
    first_party = _scan_path(_FIRST_PARTY_HEADER)
    vendored = [_scan_path(header) for header, _ in _VENDORED_HEADERS]
    assert (_REPO / _FIRST_PARTY_HEADER).is_file()

    retained, versions = filter_ignored_deps(
        [first_party, *vendored], _METADATA_DIR, use_system_resolver=False
    )
    assert sorted(retained) == sorted(vendored)
    # The scan reports the version of the pattern entry of each copy.
    assert versions == {
        dependency: [_scan_version(matcher, dependency)] for dependency in _VENDORED_DEPENDENCIES
    }


def test_version_of_entry_is_the_commit_that_the_header_names(matcher: PatternMatcher) -> None:
    # A copy that names its commit must have that commit as the version of its pattern entry.
    with_commit = 0
    for header, dependency in _VENDORED_HEADERS:
        if not (_REPO / header).is_file():
            # test_vendored_header_keeps_its_dependency reports a header that is not in the
            # repository.
            continue
        named = _VENDORED_AT_COMMIT_RE.search(_read_header(header))
        if named:
            with_commit += 1
            assert named.group(1) == _scan_version(matcher, dependency), (
                f"{header} names a commit that is not the version of the pattern entry "
                f"'{dependency}'. Change the version of the entry, and add a record with that "
                "version with 'trtllm-sbom import' and 'trtllm-sbom map-files'."
            )
    assert with_commit


def test_each_first_party_header_has_the_expected_scan_name(
    matcher: PatternMatcher, first_party_headers: list[str]
) -> None:
    expected = dict(_VENDORED_HEADERS)
    unexpected = [
        f"{header}: '{_scan_name(matcher, header)}' (expected '{expected.get(header, _FIRST_PARTY)}')"
        for header in first_party_headers
        if _scan_name(matcher, header) != expected.get(header, _FIRST_PARTY)
    ]
    assert not unexpected, (
        "The attribution scan gives these headers of the first-party directories a name that this "
        f"file does not expect. A header of TensorRT-LLM must get the name '{_FIRST_PARTY}'. "
        "A directory in the path can have the name of a dependency or of a vendor directory (for "
        "example cuda, torch or ext). If so, change the name of that directory. "
        f"{_HOW_TO_ADD_AN_ENTRY}\n" + "\n".join(unexpected)
    )


def test_first_party_directories_hide_no_header_with_third_party_marks(
    matcher: PatternMatcher, first_party_headers: list[str], fetched_repositories: set[str]
) -> None:
    marked = set()
    hidden = []
    for header in first_party_headers:
        marks = _third_party_marks(_read_header(header), fetched_repositories)
        if not marks:
            continue
        marked.add(header)
        if _scan_ignores(matcher, header):
            hidden.extend(
                f"{header}: {mark}" for mark in marks if mark not in _accepted_lines(header)
            )

    # The check has no effect if it finds no mark in the headers that have one.
    # test_vendored_header_keeps_its_dependency reports a header that is not in the repository.
    without_mark = {path for path, _ in _MARKED_HEADERS if (_REPO / path).is_file()} - marked
    assert not without_mark, (
        "The check finds no mark in these headers of _MARKED_HEADERS. Correct the marks that the "
        "check looks for, or move the headers to _UNMARKED_HEADERS:\n"
        + "\n".join(sorted(without_mark))
    )
    with_mark = {path for path, _ in _UNMARKED_HEADERS} & marked
    assert not with_mark, (
        "The check finds a mark in these headers of _UNMARKED_HEADERS. Move them to "
        "_MARKED_HEADERS:\n" + "\n".join(sorted(with_mark))
    )
    assert not hidden, (
        "These headers have a mark of a different project, but the attribution scan ignores "
        f"them as TensorRT-LLM files. {_HOW_TO_ADD_AN_ENTRY} {_HOW_TO_KEEP_FIRST_PARTY}\n"
        + "\n".join(hidden)
    )


def test_first_party_directories_hide_no_copy_of_a_file_with_a_record(
    matcher: PatternMatcher,
    first_party_headers: list[str],
    names_of_checksums: dict[str, set[str]],
) -> None:
    hidden = [
        f"{header}: the scan gives '{_scan_name(matcher, header)}', the database has a {line}"
        for header in first_party_headers
        for line in _hidden_records(matcher, header, names_of_checksums)
        if line not in _accepted_lines(header)
    ]
    assert not hidden, (
        "The attribution database has a record for the content of these headers, but the "
        "attribution scan gives them a different name. "
        f"{_HOW_TO_ADD_AN_ENTRY} {_HOW_TO_KEEP_FIRST_PARTY}\n" + "\n".join(hidden)
    )


def test_reviewed_headers_have_only_lines_that_a_check_reports(
    matcher: PatternMatcher,
    first_party_headers: list[str],
    fetched_repositories: set[str],
    names_of_checksums: dict[str, set[str]],
) -> None:
    stale = []
    for header, (_, accepted) in _REVIEWED_HEADERS.items():
        reported = []
        if header in first_party_headers:
            if _scan_ignores(matcher, header):
                reported.extend(_third_party_marks(_read_header(header), fetched_repositories))
            reported.extend(_hidden_records(matcher, header, names_of_checksums))
        if not accepted:
            stale.append(f"{header}: the entry has no accepted line")
        stale.extend(f"{header}: {line}" for line in accepted if line not in reported)
    assert not stale, (
        "No check of this file reports these lines. Remove them from _REVIEWED_HEADERS:\n"
        + "\n".join(stale)
    )


def test_vendored_dependencies_have_attribution_records(matcher: PatternMatcher) -> None:
    records = yaml.safe_load((_ATTRIBUTION_DATA / "dependency_metadata.yml").read_text())
    # The build step maps a changed header to the record that has the name and the version of the
    # scan. Thus the version of a pattern entry must be the version of a record.
    for dependency in _VENDORED_DEPENDENCIES:
        key = f"{dependency}/{_scan_version(matcher, dependency)}"
        assert key in records, (
            f"The attribution database has no record '{key}'. Add it with 'trtllm-sbom import' "
            "(scripts/attribution/README.md)."
        )
        # The wheel attribution shows the license text and the notice of the record.
        assert records[key].get("license"), (
            f"The record '{key}' has no license text. Add it with 'trtllm-sbom import'."
        )
        assert records[key].get("copyright") or records[key].get("attribution"), (
            f"The record '{key}' has no copyright text and no attribution text. "
            "Add one with 'trtllm-sbom import'."
        )
