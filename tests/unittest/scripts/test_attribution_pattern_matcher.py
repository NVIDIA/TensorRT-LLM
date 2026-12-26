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
"""Unit tests for scripts/attribution/scan/_pattern_matcher.py and map_dependencies.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

__extra_import_path__ = ["~/scripts/attribution/scan"]
# Pre-import scan helpers in dependency order; __extra_import_path__ is file-scoped.
import _constants  # noqa: F401
import _package_resolvers  # noqa: F401
from _pattern_matcher import PatternMatcher, parse_fetchcontent_path
from map_dependencies import DependencyMapper, filter_ignored_deps

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
METADATA_DIR = REPO_ROOT / "scripts/attribution/scan/metadata"


@pytest.fixture(scope="module")
def matcher() -> PatternMatcher:
    return PatternMatcher(METADATA_DIR)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (
            "/work/build/_deps/grpc-src/include/grpcpp/grpcpp.h",
            ("grpc", "src", "include/grpcpp/grpcpp.h", 26),
        ),
        (
            "_deps/protobuf-build/foo.pb.h",
            ("protobuf", "build", "foo.pb.h", 20),
        ),
        ("_deps/grpc-src", None),
        ("/usr/include/stdio.h", None),
    ],
)
def test_parse_fetchcontent_path(path: str, expected: tuple[str, str, str, int] | None) -> None:
    assert parse_fetchcontent_path(path) == expected


@pytest.mark.parametrize(
    ("rel_path", "expected_dep", "expected_ver", "expected_strategy"),
    [
        (
            "_deps/grpc-src/src/core/ext/transport/chttp2/transport/frame.h",
            "grpc",
            "v1.84.5",
            "path_alias",
        ),
        (
            "_deps/grpc-src/src/cpp/ext/filters/census/context.h",
            "grpc",
            "v1.84.5",
            "path_alias",
        ),
        ("_deps/c-ares-src/include/ares.h", "c-ares", "v1.34.9", "path_alias"),
        ("_deps/zlib-src/zlib.h", "zlib", "v1.4", "path_alias"),
        (
            "_deps/grpc-src/third_party/address_sorting/include/address_sorting/address_sorting.h",
            "address-sorting",
            "v1.84.5",
            "path_alias",
        ),
        ("_deps/grpc-src/third_party/upb/upb/base/status.h", "upb", "v1.84.5", "path_alias"),
        ("_deps/grpc-src/third_party/xxhash/xxhash.h", "xxhash", "v1.84.5", "path_alias"),
        ("_deps/protobuf-build/foo.pb.h", "tensorrt-llm", "any", "path_alias"),
        (
            "_deps/grpc-build/third_party/cares/cares/ares_build.h",
            "tensorrt-llm",
            "any",
            "path_alias",
        ),
        ("_deps/grpc-build/third_party/zlib/zconf.h", "tensorrt-llm", "any", "path_alias"),
        (
            "_deps/grpc-build/libgrpc++_unsecure.a",
            "grpc",
            "v1.84.5",
            "fetchcontent_build_archive",
        ),
        (
            "_deps/grpc-build/libaddress_sorting.a",
            "address-sorting",
            "v1.84.5",
            "fetchcontent_build_archive",
        ),
        (
            "_deps/grpc-build/libupb_base_lib.a",
            "upb",
            "v1.84.5",
            "fetchcontent_build_archive",
        ),
        (
            "_deps/grpc-build/libutf8_range_lib.a",
            "utf8-range",
            "v1.84.5",
            "fetchcontent_build_archive",
        ),
        (
            "_deps/grpc-build/third_party/cares/cares/lib/libcares.a",
            "c-ares",
            "v1.34.9",
            "fetchcontent_build_archive",
        ),
        (
            "_deps/grpc-build/third_party/zlib/libz.a",
            "zlib",
            "v1.4",
            "fetchcontent_build_archive",
        ),
        (
            "_deps/protobuf-build/libprotobuf.a",
            "protobuf",
            "v33.6",
            "fetchcontent_build_archive",
        ),
        (
            "_deps/protobuf-build/third_party/utf8_range/libutf8_range.a",
            "utf8-range",
            "v33.6",
            "fetchcontent_build_archive",
        ),
    ],
)
def test_match_fetchcontent_and_build_paths(
    matcher: PatternMatcher,
    rel_path: str,
    expected_dep: str,
    expected_ver: str,
    expected_strategy: str,
) -> None:
    full_path = f"/work/{REPO_ROOT.name}/cpp/build/{rel_path}"
    mapping = matcher.match(full_path)
    assert mapping is not None
    assert mapping.dependency == expected_dep
    assert mapping.version == expected_ver
    assert mapping.strategy == expected_strategy
    assert matcher.has_unknown_vendor(full_path) is False


def test_per_parent_version_cache_for_shared_vendored_dep() -> None:
    fresh = PatternMatcher(METADATA_DIR)
    grpc_utf8 = "/work/build/_deps/grpc-src/third_party/utf8_range/utf8_range.h"
    pb_utf8 = "/work/build/_deps/protobuf-src/third_party/utf8_range/utf8_range_neon.inc"

    first = fresh.match(grpc_utf8)
    second = fresh.match(pb_utf8)
    assert first is not None and (first.dependency, first.version) == ("utf8-range", "v1.84.5")
    assert second is not None and (second.dependency, second.version) == ("utf8-range", "v33.6")

    reverse = PatternMatcher(METADATA_DIR)
    rev_first = reverse.match(pb_utf8)
    rev_second = reverse.match(grpc_utf8)
    assert rev_first is not None and (rev_first.dependency, rev_first.version) == (
        "utf8-range",
        "v33.6",
    )
    assert rev_second is not None and (rev_second.dependency, rev_second.version) == (
        "utf8-range",
        "v1.84.5",
    )


def test_narrowed_tensorrt_llm_project_alias(matcher: PatternMatcher) -> None:
    native_hdr = f"/work/{REPO_ROOT.name}/tensorrt_llm/executor/native/engineWire.h"
    # A directory below tensorrt_llm/ that has no rule stays unmatched.
    unlisted_hdr = f"/work/{REPO_ROOT.name}/tensorrt_llm/_torch/modules/example/csrc/kernel.cuh"
    # The Modeling V2 source directories are first-party. A copy of code from a different project
    # in these directories keeps the name of that project. These paths are examples.
    # tests/unittest/_torch/modeling_v2/test_modeling_v2_native_attribution.py examines the
    # headers of the repository.
    models = f"/work/{REPO_ROOT.name}/tensorrt_llm/_torch/modeling_v2/models"
    first_party_hdr = f"{models}/example_family/csrc/exampleKernel.cuh"
    vendored_hdr = f"{models}/example_family/csrc/msa_vllm_topk/exampleTopk.cuh"

    native_match = matcher.match(native_hdr)
    assert native_match is not None
    assert native_match.dependency == "tensorrt-llm"
    assert matcher.match(unlisted_hdr) is None
    first_party_match = matcher.match(first_party_hdr)
    assert first_party_match is not None
    assert first_party_match.dependency == "tensorrt-llm"
    vendored_match = matcher.match(vendored_hdr)
    assert vendored_match is not None
    assert vendored_match.dependency == "msa-vllm"


def test_pattern_files_load_with_no_warning(capfd: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("jsonschema")
    PatternMatcher(METADATA_DIR)
    # The matcher reports a pattern file that it cannot use as a warning on stderr.
    assert "Warning:" not in capfd.readouterr().err


def test_pattern_file_version_is_the_version_of_its_files(tmp_path: Path) -> None:
    (tmp_path / "example.yml").write_text(
        "name: example\n"
        "description: Example entry with a version\n"
        "version: 1.2.3\n"
        "directory_matches:\n"
        "- example_dir\n"
    )
    mapping = PatternMatcher(tmp_path).match("/work/project/example_dir/include/example.h")
    assert mapping is not None
    assert (mapping.dependency, mapping.version) == ("example", "1.2.3")


def test_pattern_file_version_does_not_replace_a_fetched_version(tmp_path: Path) -> None:
    (tmp_path / "example.yml").write_text(
        "name: example\n"
        "description: Example entry for a fetched dependency\n"
        "version: 1.2.3\n"
        "directory_matches:\n"
        "- example_dir\n"
    )
    fetch_content_json = tmp_path / "fetch_content.json"
    fetch_content_json.write_text(
        json.dumps({"dependencies": [{"name": "example", "git_tag": "v2.0.0"}]})
    )
    matcher = PatternMatcher(tmp_path, fetch_content_json)
    # The tag of the fetched dependency has priority over the version of the pattern file.
    for path in (
        "/work/project/example_dir/include/example.h",
        "/work/build/_deps/example-src/include/example.h",
    ):
        mapping = matcher.match(path)
        assert mapping is not None
        assert (mapping.dependency, mapping.version) == ("example", "v2.0.0")


def test_pattern_file_version_does_not_replace_the_tag_of_the_fetched_tree(tmp_path: Path) -> None:
    (tmp_path / "copied.yml").write_text(
        "name: copied\n"
        "description: Example entry for a copy of code\n"
        "version: 1.2.3\n"
        "directory_matches:\n"
        "- copied_dir\n"
    )
    fetch_content_json = tmp_path / "fetch_content.json"
    fetch_content_json.write_text(
        json.dumps({"dependencies": [{"name": "example", "git_tag": "v2.0.0"}]})
    )
    matcher = PatternMatcher(tmp_path, fetch_content_json)
    # A file below the source tree of a fetched dependency gets the tag of that dependency.
    in_tree = matcher.match("/work/build/_deps/example-src/copied_dir/copied.h")
    assert in_tree is not None
    assert (in_tree.dependency, in_tree.version) == ("copied", "v2.0.0")
    in_project = matcher.match("/work/project/copied_dir/copied.h")
    assert in_project is not None
    assert (in_project.dependency, in_project.version) == ("copied", "1.2.3")


def test_two_versions_for_one_name_give_a_warning(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    for name, version, directory in (("a", "1.0.0", "copy_one"), ("b", "2.0.0", "copy_two")):
        (tmp_path / f"{name}.yml").write_text(
            "name: example\n"
            "description: Example entry with a version\n"
            f"version: {version}\n"
            "directory_matches:\n"
            f"- {directory}\n"
        )
    PatternMatcher(tmp_path)
    # A version key applies to the name, so two entries of one name cannot have two versions.
    assert "Second version '2.0.0' for 'example' in b.yml" in capfd.readouterr().err


def test_one_version_for_two_entries_of_one_name_gives_no_warning(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    for name, directory in (("a", "copy_one"), ("b", "copy_two")):
        (tmp_path / f"{name}.yml").write_text(
            "name: example\n"
            "description: Example entry with a version\n"
            "version: 1.0.0\n"
            "directory_matches:\n"
            f"- {directory}\n"
        )
    matcher = PatternMatcher(tmp_path)
    assert capfd.readouterr().err == ""
    for directory in ("copy_one", "copy_two"):
        mapping = matcher.match(f"/work/project/{directory}/example.h")
        assert mapping is not None
        assert (mapping.dependency, mapping.version) == ("example", "1.0.0")


def test_pattern_file_version_with_a_slash_gives_a_warning(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("jsonschema")
    (tmp_path / "_schema.yml").write_text((METADATA_DIR / "_schema.yml").read_text())
    (tmp_path / "example.yml").write_text(
        "name: example\n"
        "description: Example entry with a version that is a tag with a slash\n"
        "version: release/v1.2.3\n"
        "directory_matches:\n"
        "- example_dir\n"
    )
    PatternMatcher(tmp_path)
    # The record key of the attribution database is "<name>/<version>".
    assert "Validation error in example.yml" in capfd.readouterr().err


def test_leaf_file_under_vendor_marker_not_inferred(matcher: PatternMatcher) -> None:
    leaf = "/work/build/_deps/grpc-src/third_party/README.md"
    mapping = matcher.match(leaf)
    assert mapping is not None
    assert mapping.dependency == "grpc"
    assert matcher.has_unknown_vendor(leaf) is False


def test_unknown_vendor_archive_under_fetchcontent_build_dir_stays_unmapped(
    matcher: PatternMatcher,
) -> None:
    unknown_archive = (
        f"/work/{REPO_ROOT.name}/cpp/build/_deps/grpc-build/third_party/mystery/libmystery.a"
    )
    assert matcher.has_unknown_vendor(unknown_archive) is True
    mapper = DependencyMapper(METADATA_DIR, use_system_resolver=False)
    assert mapper.map_file(unknown_archive) is None


def test_unknown_vendor_header_under_fetchcontent_build_dir_retained(
    matcher: PatternMatcher,
) -> None:
    paths = [
        f"/work/{REPO_ROOT.name}/cpp/build/_deps/protobuf-build/third_party/mystery/mystery.h",
        f"/work/{REPO_ROOT.name}/cpp/build/_deps/cutlass-build/third_party/mystery/mystery.h",
        f"/work/{REPO_ROOT.name}/cpp/build/_deps/grpc-build/third_party/mystery/mystery.h",
        f"/work/{REPO_ROOT.name}/cpp/build/_deps/protobuf-build/third_party/mystery/zconf.h",
    ]
    mapper = DependencyMapper(METADATA_DIR, use_system_resolver=False)
    for path in paths:
        assert matcher.has_unknown_vendor(path) is True
        matched = matcher.match(path)
        assert matched is None or matched.dependency != "tensorrt-llm"
        assert mapper.map_file(path) is None

    kept, versions = filter_ignored_deps(paths, METADATA_DIR, use_system_resolver=False)
    assert kept == paths
    assert versions == {}


def test_unregistered_header_under_in_tree_fetchcontent_build_dir_retained(
    matcher: PatternMatcher,
) -> None:
    base = f"/work/{REPO_ROOT.name}/cpp/build/_deps"
    paths = [
        f"{base}/grpc-build/unregistered.h",
        f"{base}/grpc-build/include/custom_header.h",
        f"{base}/grpc-build/third_party/leaf_vendor.h",
        f"{base}/protobuf-build/unregistered.h",
        f"{base}/cutlass-build/unregistered.h",
        f"{base}/c-ares-build/unregistered.h",
    ]
    mapper = DependencyMapper(METADATA_DIR, use_system_resolver=False)
    for path in paths:
        assert matcher.match(path) is None
        assert mapper.map_file(path) is None

    kept, versions = filter_ignored_deps(paths, METADATA_DIR, use_system_resolver=False)
    assert kept == paths
    assert versions == {}


def test_filter_ignored_deps_preserves_unevidenced_build_archives() -> None:
    grpc_archive = f"/work/{REPO_ROOT.name}/cpp/build/_deps/grpc-build/libgrpc++_unsecure.a"
    cares_archive = (
        f"/work/{REPO_ROOT.name}/cpp/build/_deps/grpc-build/third_party/cares/cares/lib/libcares.a"
    )
    grpc_header = f"/work/{REPO_ROOT.name}/cpp/build/_deps/grpc-src/include/grpcpp/grpcpp.h"
    cares_header = f"/work/{REPO_ROOT.name}/cpp/build/_deps/c-ares-src/include/ares.h"

    # Without matching non-archive source evidence, archives stay in coverage inputs.
    kept, versions = filter_ignored_deps(
        [grpc_archive, cares_archive], METADATA_DIR, use_system_resolver=False
    )
    assert grpc_archive in kept
    assert cares_archive in kept
    assert versions == {"c-ares": ["v1.34.9"], "grpc": ["v1.84.5"]}

    # Once source headers establish (dep, version), the compiled archive is skipped.
    kept_with_src, versions_with_src = filter_ignored_deps(
        [grpc_archive, cares_archive, grpc_header, cares_header],
        METADATA_DIR,
        use_system_resolver=False,
    )
    assert grpc_archive not in kept_with_src
    assert cares_archive not in kept_with_src
    assert grpc_header in kept_with_src
    assert cares_header in kept_with_src
    assert versions_with_src == {"c-ares": ["v1.34.9"], "grpc": ["v1.84.5"]}


def test_filter_ignored_deps_retains_grpc_bundled_archives_on_partial_inputs() -> None:
    base = f"/work/{REPO_ROOT.name}/cpp/build/_deps"
    grpc_header = f"{base}/grpc-src/include/grpcpp/grpcpp.h"
    addr_archive = f"{base}/grpc-build/libaddress_sorting.a"
    upb_archive = f"{base}/grpc-build/libupb_base_lib.a"
    utf8_archive = f"{base}/grpc-build/libutf8_range_lib.a"
    pb_utf8_header = f"{base}/protobuf-src/third_party/utf8_range/utf8_range.h"

    # A gRPC header alone must not drop bundled archives from distinct components.
    kept, versions = filter_ignored_deps(
        [grpc_header, addr_archive, upb_archive, utf8_archive],
        METADATA_DIR,
        use_system_resolver=False,
    )
    assert grpc_header in kept
    assert addr_archive in kept
    assert upb_archive in kept
    assert utf8_archive in kept
    assert versions == {
        "address-sorting": ["v1.84.5"],
        "grpc": ["v1.84.5"],
        "upb": ["v1.84.5"],
        "utf8-range": ["v1.84.5"],
    }

    # A protobuf utf8-range header (v33.6) must not drop gRPC's utf8-range archive (v1.84.5).
    kept_pb, _ = filter_ignored_deps(
        [grpc_header, pb_utf8_header, utf8_archive],
        METADATA_DIR,
        use_system_resolver=False,
    )
    assert utf8_archive in kept_pb

    # Each bundled archive is dropped only when a non-archive input evidences that exact (dep, ver).
    addr_hdr = (
        f"{base}/grpc-src/third_party/address_sorting/include/address_sorting/address_sorting.h"
    )
    upb_hdr = f"{base}/grpc-src/third_party/upb/upb/base/status.h"
    utf8_hdr = f"{base}/grpc-src/third_party/utf8_range/utf8_range.h"
    kept_full, _ = filter_ignored_deps(
        [grpc_header, addr_archive, upb_archive, utf8_archive, addr_hdr, upb_hdr, utf8_hdr],
        METADATA_DIR,
        use_system_resolver=False,
    )
    assert addr_archive not in kept_full
    assert upb_archive not in kept_full
    assert utf8_archive not in kept_full
    assert {grpc_header, addr_hdr, upb_hdr, utf8_hdr}.issubset(kept_full)


def test_get_source_root_for_fetchcontent_and_vendored_dirs(
    matcher: PatternMatcher, tmp_path: Path
) -> None:
    grpc_root = tmp_path / "_deps" / "grpc-src"
    ext_dir = grpc_root / "src" / "core" / "ext" / "transport" / "chttp2"
    upb_dir = grpc_root / "third_party" / "upb" / "upb"
    cares_root = tmp_path / "_deps" / "c-ares-src" / "include"
    for d in (ext_dir, upb_dir, cares_root):
        d.mkdir(parents=True)

    ext_hdr = f"{tmp_path}//_deps/grpc-src/src/core/ext/transport/chttp2/frame.h"
    upb_hdr = str(upb_dir / "status.h")
    cares_hdr = str(cares_root / "ares.h")

    assert matcher.get_source_root(ext_hdr, "grpc") == grpc_root
    assert matcher.get_source_root(upb_hdr, "upb") == grpc_root / "third_party" / "upb"
    assert matcher.get_source_root(cares_hdr, "c-ares") == tmp_path / "_deps" / "c-ares-src"
