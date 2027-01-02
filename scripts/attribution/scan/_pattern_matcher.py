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
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Dict, Optional, Set

import yaml
from _constants import COPYRIGHT_PATTERNS, LICENSE_PATTERNS
from _package_resolvers import _find_matching_files

try:
    from jsonschema import ValidationError, validate

    JSONSCHEMA_AVAILABLE = True
except ImportError:
    JSONSCHEMA_AVAILABLE = False
    ValidationError = Exception  # type: ignore


VENDOR_MARKERS = [
    "3rdparty/",
    "third-party/",
    "thirdparty/",
    "third_party/",
    "external/",
    "externals/",
    "vendor/",
    "vendored/",
    "deps/",
    "ext/",
]
# _deps is not in VENDOR_MARKERS because it would interfere with vendor
# inference in match(). It is checked separately in has_unknown_vendor().
_VENDOR_MARKER_NAMES: frozenset[str] = frozenset(m.rstrip("/") for m in VENDOR_MARKERS)
_FETCHCONTENT_DEPS_RE = re.compile(r"(?:^|/)_deps/([^/]+)-(src|build)/(.*)$")
_ARCHIVE_BASENAME_RE = re.compile(r"\.(?:a|so(?:\.\d+)*)$")
# Known generated non-archive artifacts emitted into _deps/<name>-build/
# (CMake configure_file headers and protoc outputs). Restricting build-dir
# exemption to this explicit set prevents unregistered headers from being dropped.
_KNOWN_GENERATED_BUILD_BASENAMES: frozenset[str] = frozenset(
    {
        "ares_build.h",
        "ares_config.h",
        "zconf.h",
    }
)
_KNOWN_GENERATED_BUILD_SUFFIXES: tuple[str, ...] = (
    ".pb.h",
    ".pb.cc",
)


def parse_fetchcontent_path(path: str) -> tuple[str, str, str, int] | None:
    """Parse ``_deps/<name>-(src|build)/<remainder>`` into ``(name, kind, remainder, root_end)``."""
    match = _FETCHCONTENT_DEPS_RE.search(path)
    if not match:
        return None
    return match.group(1), match.group(2), match.group(3), match.end(2)


def _is_archive_path(path: str) -> bool:
    """Return True if *path* is a static or shared library archive."""
    return bool(_ARCHIVE_BASENAME_RE.search(os.path.basename(path)))


def _is_known_generated_build_file(path: str) -> bool:
    """Return True if *path* matches an explicit generated build-artifact name."""
    basename = os.path.basename(path).lower()
    return basename in _KNOWN_GENERATED_BUILD_BASENAMES or basename.endswith(
        _KNOWN_GENERATED_BUILD_SUFFIXES
    )


def _iter_marker_matches(
    path_lower: str,
    markers: Sequence[str],
    *,
    require_subdir: bool,
) -> Iterator[tuple[int, int, str]]:
    """Yield (comp_start, comp_end, component) after each boundary-aligned marker."""
    for marker in markers:
        pos = 0
        while (idx := path_lower.find(marker, pos)) != -1:
            if idx > 0 and path_lower[idx - 1] != "/":
                pos = idx + 1
                continue
            start = idx + len(marker)
            end = path_lower.find("/", start)
            if end == -1:
                if require_subdir:
                    break
                end = len(path_lower)
            yield start, end, path_lower[start:end]
            pos = end


def pattern_files(metadata_dir: Path) -> list[Path]:
    """Return the pattern files of *metadata_dir*, sorted by name.

    A YAML file with a name that starts with ``_`` is not a pattern file.
    """
    return [path for path in sorted(metadata_dir.glob("*.yml")) if not path.name.startswith("_")]


def read_pattern_entries(pattern_file: Path) -> list[Dict[str, Any]]:
    """Return the dependency entries of one pattern file.

    A pattern file holds one entry, or a list of entries below the key ``dependencies``.
    """
    with open(pattern_file) as f:
        data = yaml.safe_load(f)
    return data.get("dependencies", [data] if "name" in data else [])


@dataclass
class DependencyMapping:
    """Maps a file to a dependency."""

    file_path: str
    dependency: str
    version: str = ""
    confidence: str = "high"
    strategy: str = ""
    raw_package: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PatternMatcher:
    """Resolves files using YAML patterns and FetchContent data."""

    def __init__(self, metadata_dir: Path, fetch_content_json: Optional[Path] = None):
        self.patterns: Dict[str, str] = {}  # basename/flag -> dependency
        self.path_aliases: Dict[str, str] = {}  # path pattern -> dependency
        self.absolute_roots: Dict[
            str, str
        ] = {}  # dependency -> absolute path (from absolute directory_matches)
        self.known_names: Set[str] = set()
        self._non_vendor_prefixes: Set[str] = set()
        self.fetch_content: Dict[str, Dict[str, Any]] = {}
        self._fetch_content_by_dir: dict[str, str] = {}
        # dependency -> version of its YAML entry, for files with no other version source
        self._yaml_versions: Dict[str, str] = {}
        self._version_cache: Dict[str, str] = {}
        self._warnings: Set[str] = set()

        if (metadata_dir / "_schema.yml").exists() and JSONSCHEMA_AVAILABLE:
            with open(metadata_dir / "_schema.yml") as f:
                self._schema = yaml.safe_load(f)
        else:
            self._schema = None

        self._load_yaml(metadata_dir)
        self._load_fetch_content(
            fetch_content_json or Path(__file__).parents[3] / "3rdparty/fetch_content.json"
        )
        self._add_project_root_pattern()

    def _load_yaml(self, metadata_dir: Path):
        for yaml_file in pattern_files(metadata_dir):
            try:
                for dep in read_pattern_entries(yaml_file):
                    self._add_dependency(dep, yaml_file)
            except Exception as e:
                print(f"Warning: Error loading {yaml_file.name}: {e}", file=sys.stderr)

    def _add_dependency(self, dep: Dict, source: Path):
        if self._schema and JSONSCHEMA_AVAILABLE:
            try:
                validate(instance=dep, schema=self._schema)
            except ValidationError as e:
                print(f"Warning: Validation error in {source.name}: {e.message}", file=sys.stderr)

        name = dep.get("name")
        if not name:
            return

        if dep.get("version"):
            version = str(dep["version"])
            if self._yaml_versions.get(name, version) != version:
                print(
                    f"Warning: Second version '{version}' for '{name}' in {source.name}",
                    file=sys.stderr,
                )
            self._yaml_versions[name] = version

        for key in dep.get("basename_matches", []):
            if key in self.patterns and key not in self._warnings:
                print(f"Warning: Duplicate pattern '{key}' in {source.name}", file=sys.stderr)
                self._warnings.add(key)
            self.patterns[key] = name

        for comp in dep.get("directory_matches", []):
            if comp in self.path_aliases and comp not in self._warnings:
                print(f"Warning: Duplicate path '{comp}' in {source.name}", file=sys.stderr)
                self._warnings.add(comp)
            self.path_aliases[comp] = name
            comp_lower = comp.lower()
            self.known_names.add(comp_lower)
            # If an explicit directory_matches entry ends in a vendor marker word
            # (e.g. "_deps/grpc-src/src/core/ext"), record it so subdirectories
            # beneath it are treated as part of that dependency, not unknown vendors.
            comp_norm = comp_lower.rstrip("/")
            if comp_norm.rsplit("/", 1)[-1] in _VENDOR_MARKER_NAMES:
                self._non_vendor_prefixes.add(comp_norm + "/")
            # Register vendored directory components so multi-segment patterns like
            # "_deps/grpc-src/third_party/address_sorting" satisfy has_unknown_vendor().
            for _, _, vendored_comp in _iter_marker_matches(
                comp_lower, VENDOR_MARKERS, require_subdir=False
            ):
                if vendored_comp:
                    self.known_names.add(vendored_comp)
            # Absolute paths are used directly as source roots
            if comp.startswith("/"):
                self.absolute_roots[name] = comp

        self.known_names.add(name.lower())

    def _load_fetch_content(self, path: Path):
        try:
            with open(path) as f:
                data = json.load(f)
            for dep in data.get("dependencies", []):
                name = dep.get("name")
                if not name:
                    continue
                display = dep.get("display_name", name)
                self.path_aliases[f"_deps/{name}-src"] = display
                self.known_names.update(
                    [
                        display.lower(),
                        f"{name}-src".lower(),
                        f"{name}-build".lower(),
                        f"{name}-subbuild".lower(),
                    ]
                )
                self.fetch_content[display] = dep
                self._fetch_content_by_dir[name.lower()] = display
        except Exception as e:
            print(f"Warning: Error loading fetch_content.json: {e}", file=sys.stderr)

    def _add_project_root_pattern(self):
        """Add internal TensorRT-LLM directory aliases mapped to tensorrt-llm.

        These aliases map the C++ tree and the native sources of the executor.
        metadata/tensorrt-llm.yml maps the Modeling V2 source directories.
        A file below a mapped directory gets the name tensorrt-llm, and the scan ignores it.
        These files are the exceptions:
        - a file that an entry of a different project matches (file name or deeper directory)
        - a file below a fetched source tree
        - a file below a fetched build tree that is not a known generated file
        - a file below a vendor directory such as ext/<name>/
        Thus code of a different project below a mapped directory must have an entry of its own
        in metadata/.
        Other directories below tensorrt_llm/ have no alias, so the scan reports their files.
        """
        # Get project root (4 levels up: scan -> attribution -> scripts -> root)
        project_root = Path(__file__).resolve().parents[3]
        root_name = project_root.name
        self.path_aliases[f"{root_name}/cpp"] = "tensorrt-llm"
        self.path_aliases[f"{root_name}/tensorrt_llm/executor/native"] = "tensorrt-llm"
        self.known_names.add(root_name.lower())

    def _get_known_fetchcontent_build_dep(self, path: str) -> str | None:
        """Return the owning dependency if *path* lies under a known ``_deps/<name>-build/``."""
        parsed = parse_fetchcontent_path(path)
        if not parsed or parsed[1] != "build":
            return None
        name_lower = parsed[0].lower()
        if f"{name_lower}-build" not in self.known_names:
            return None
        return self._fetch_content_by_dir.get(name_lower, parsed[0])

    def match(self, file_path: str) -> Optional[DependencyMapping]:
        """Match file to dependency using patterns, path aliases, or library inference."""
        basename = os.path.basename(file_path)
        fc_build_dep = self._get_known_fetchcontent_build_dep(file_path)
        is_archive = _is_archive_path(file_path)

        # Exact pattern match
        for key in [basename, file_path]:
            if key in self.patterns:
                dep = self.patterns[key]
                strategy = (
                    "fetchcontent_build_archive"
                    if fc_build_dep is not None and is_archive
                    else "pattern_match"
                )
                return DependencyMapping(
                    file_path=file_path,
                    dependency=dep,
                    version=self._get_version(dep, file_path),
                    strategy=strategy,
                )

        # Path alias match (rightmost match end wins; break ties by pattern length),
        # including vendor inference.
        parts = [p for p in file_path.split("/") if p]
        best_match: Optional[DependencyMapping] = None
        best_pos, best_len = -1, 0

        if (
            fc_build_dep is not None
            and not is_archive
            and not self.has_unknown_vendor(file_path)
            and _is_known_generated_build_file(file_path)
        ):
            # Known generated artifacts (such as CMake config headers or protoc
            # outputs) under _deps/<name>-build/ are build outputs, not upstream sources.
            return DependencyMapping(
                file_path=file_path,
                dependency="tensorrt-llm",
                version=self._get_version("tensorrt-llm", file_path),
                confidence="medium",
                strategy="path_alias",
            )

        match_strategy = "path_alias"
        if fc_build_dep is not None:
            # Prevent ancestor aliases (such as "<repo>/cpp" -> "tensorrt-llm")
            # from swallowing unregistered files under _deps/<name>-build/.
            parsed = parse_fetchcontent_path(file_path)
            if parsed is not None:
                prefix_parts = [p for p in file_path[: parsed[3]].split("/") if p]
                best_pos = len(prefix_parts) - 1
                best_len = 2
                if is_archive:
                    # Map FetchContent build archives to their dependency, not tensorrt-llm.
                    # Release filtering then checks independent source evidence before skipping.
                    match_strategy = "fetchcontent_build_archive"
                    best_match = DependencyMapping(
                        file_path=file_path,
                        dependency=fc_build_dep,
                        version=self._get_version(fc_build_dep, file_path),
                        confidence="medium",
                        strategy=match_strategy,
                    )

        for pattern, dep in self.path_aliases.items():
            pattern_parts = pattern.strip("/").split("/")
            plen = len(pattern_parts)
            for i in range(len(parts) - plen + 1):
                if all(fnmatch(parts[i + j], pp) for j, pp in enumerate(pattern_parts)):
                    end_pos = i + plen - 1
                    if end_pos > best_pos or (end_pos == best_pos and plen > best_len):
                        best_pos = end_pos
                        best_len = plen
                        best_match = DependencyMapping(
                            file_path=file_path,
                            dependency=dep,
                            version=self._get_version(dep, file_path),
                            confidence="medium",
                            strategy=match_strategy,
                        )

        # Vendor inference: check if any vendor marker directory appears strictly
        # deeper than best match and precedes a subdirectory (not a leaf filename).
        # e.g., "deepgemm-src/third-party/cutlass/..." -> infer "cutlass"
        for i, part in enumerate(parts):
            if part.lower() in _VENDOR_MARKER_NAMES and i + 2 < len(parts):
                if i > best_pos:
                    inferred_dep = parts[i + 1]
                    if inferred_dep and not inferred_dep.startswith("."):
                        best_pos = i + 1
                        best_match = DependencyMapping(
                            file_path=file_path,
                            dependency=inferred_dep,
                            version=self._get_git_version(file_path),
                            confidence="medium",
                            strategy="vendor_inference",
                        )

        if best_match:
            return best_match

        # Generic library inference (only for third-party libraries)
        lib_match = re.match(r"^lib([a-zA-Z0-9_-]+)\.(?:so|a)(?:\.\d+)*$", basename)
        if lib_match:
            return DependencyMapping(
                file_path=file_path,
                dependency=lib_match.group(1),
                confidence="low",
                strategy="library_inference",
            )

        return None

    def _get_version(self, dep: str, file_path: str) -> str:
        # FetchContent version
        if dep in self.fetch_content:
            return self.fetch_content[dep].get("git_tag", "")

        # Git submodule version
        if "/_deps/" in file_path:
            version = self._get_git_version(file_path)
            if version:
                return version

        # Special cases. The version of the YAML entry is the last source.
        return self._get_special_version(dep, file_path) or self._yaml_versions.get(dep, "")

    def _get_git_version(self, file_path: str) -> str:
        """Get version from git submodule."""
        current = os.path.dirname(file_path)
        while current and "/_deps/" in current:
            if current in self._version_cache:
                return self._version_cache[current]
            if os.path.isfile(os.path.join(current, ".git")):
                try:
                    result = subprocess.run(
                        ["git", "describe", "--tags", "--always"],
                        cwd=current,
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    version = result.stdout.strip() if result.returncode == 0 else ""
                    self._version_cache[current] = version
                    return version
                except Exception:
                    self._version_cache[current] = ""
            current = os.path.dirname(current)
        return ""

    def _get_special_version(self, dep: str, file_path: str) -> str:
        """Extract version for special dependencies from header files."""
        parsed = parse_fetchcontent_path(file_path)
        parent = parsed[0] if parsed else None
        cache_key = f"special:{dep}:{parent}" if parent else f"special:{dep}"
        if cache_key in self._version_cache:
            return self._version_cache[cache_key]

        version = ""
        configs = {
            "cpython": (r"/opt/python/(\d+\.\d+\.\d+)/", None, None),
            "tensorrt-llm": "any",
            "tensorrt": (
                r"(.*/tensorrt/include)/",
                "NvInferVersion.h",
                [(r"TRT_(\w+)_ENTERPRISE\s+(\d+)", ["MAJOR", "MINOR", "PATCH"])],
            ),
            "cuda": (
                r"(.*/cuda[^/]*/(?:targets/[^/]+/)?include)/",
                "cuda_runtime_api.h",
                [
                    (
                        r"CUDART_VERSION\s+(\d+)",
                        lambda m: f"{int(m.group(1)) // 1000}.{(int(m.group(1)) % 1000) // 10}",
                    )
                ],
            ),
            "ucx": (
                r"(.*/ucx/include)/",
                "ucp/api/ucp_version.h",
                [(r"UCP_API_(\w+)\s+(\d+)", ["MAJOR", "MINOR"])],
            ),
            "nixl": (
                r"(/opt/nvidia/nvda_nixl)/",
                "VERSION",
                [(r"(\S+)", lambda m: m.group(1))],
            ),
            "openmpi": (
                r"(/opt/hpcx)/",
                "VERSION",
                # Extract HPC-X version (e.g., "HPC-X v2.25.1" -> "hpcx-2.25.1")
                [(r"HPC-X v(\S+)", lambda m: f"hpcx-{m.group(1)}")],
            ),
            "nvshmem": (
                r"(.*/nvshmem-build)/",
                "NVSHMEMVersion.cmake",
                # Extract version from set(PACKAGE_VERSION "3.2.5.1")
                [(r'set\(PACKAGE_VERSION "([^"]+)"\)', lambda m: m.group(1))],
            ),
            "mooncake": (
                r"(/usr/local/Mooncake)/",
                "VERSION",
                [(r"(\S+)", lambda m: m.group(1))],
            ),
        }

        if dep not in configs:
            # Vendored dep - use parent version
            if parent:
                parent_dep = self._fetch_content_by_dir.get(parent.lower(), parent)
                if parent_dep in self.fetch_content:
                    version = self.fetch_content[parent_dep].get("git_tag", "")
            self._version_cache[cache_key] = version
            return version

        if isinstance(configs[dep], str):
            version = configs[dep]
            self._version_cache[cache_key] = version
            return version

        dir_pattern, header, extractors = configs[dep]

        if dir_pattern:
            path_match = re.search(dir_pattern, file_path)
            if path_match:
                if header is None:
                    # Version is in the path capture group (e.g., cpython)
                    version = path_match.group(1)
                elif extractors:
                    header_path = os.path.join(path_match.group(1), header)
                    if os.path.isfile(header_path):
                        try:
                            with open(header_path) as f:
                                content = f.read()
                            for pattern, processor in extractors:
                                if callable(processor):
                                    m = re.search(pattern, content)
                                    if m:
                                        version = processor(m)
                                else:
                                    vals = {}
                                    for m in re.finditer(pattern, content):
                                        vals[m.group(1)] = m.group(2)
                                    if all(k in vals for k in processor):
                                        version = ".".join(vals[k] for k in processor)
                        except Exception:
                            pass

        self._version_cache[cache_key] = version
        return version

    def _is_non_vendor_prefix(self, prefix_lower: str) -> bool:
        return any(
            prefix_lower == nv or prefix_lower.endswith("/" + nv)
            for nv in self._non_vendor_prefixes
        )

    def has_unknown_vendor(self, file_path: str) -> bool:
        """Check if file is in an unknown vendor or FetchContent directory."""
        path_lower = file_path.lower()
        for start, _, component in _iter_marker_matches(
            path_lower, (*VENDOR_MARKERS, "_deps/"), require_subdir=True
        ):
            if self._is_non_vendor_prefix(path_lower[:start]):
                continue
            if component and component not in self.known_names:
                return True
        return False

    def get_source_root(self, file_path: str, dependency: str = "") -> Optional[Path]:
        """Get source root for file (handles vendored deps).

        Supports multiple build system patterns:
        - FetchContent: /_deps/<name>-src/
        - ExternalProject: /<name>-build/ (e.g., nvshmem-build)
        - Container install paths via install_path in YAML metadata
        """
        # Check if dependency has an absolute path in directory_matches
        if dependency and dependency in self.absolute_roots:
            return Path(self.absolute_roots[dependency])

        # Try FetchContent pattern first: /_deps/<name>-src/
        fc_dep_name: Optional[str] = None
        parsed = parse_fetchcontent_path(file_path)
        if parsed and parsed[1] == "src":
            fc_dep_name = parsed[0].lower()
            root = Path(file_path[: parsed[3]])
            remainder = parsed[2]
            remainder_offset = parsed[3] + 1
        else:
            # Try ExternalProject pattern: /<name>-build/
            match = re.search(r"/([^/]+-build)/", file_path)
            if match:
                root = Path(file_path[: match.end() - 1])
                remainder = file_path[match.end() :]
                remainder_offset = match.end()
            else:
                return None

        remainder_lower = remainder.lower()

        # Check path_aliases that represent subdirectories (e.g., csrc/cutlass or
        # _deps/grpc-src/third_party/upb). Longest matching subdirectory wins
        # over generic vendor markers.
        best_vendor_root: Optional[Path] = None
        best_pattern_len = -1
        for pattern in self.path_aliases:
            pattern_lower = pattern.lower().rstrip("/")
            if f"{pattern_lower}/" in self._non_vendor_prefixes:
                continue
            if pattern_lower.startswith("_deps/"):
                fc_sub = parse_fetchcontent_path(pattern_lower)
                if (
                    not fc_sub
                    or fc_sub[1] != "src"
                    or fc_dep_name is None
                    or fc_sub[0] != fc_dep_name
                ):
                    continue
                sub_pattern = fc_sub[2]
            else:
                sub_pattern = pattern_lower
            if not sub_pattern:
                continue
            search_pos = 0
            while (idx := remainder_lower.find(sub_pattern, search_pos)) != -1:
                end_idx = idx + len(sub_pattern)
                # Ensure it's a directory boundary match
                if (idx == 0 or remainder[idx - 1] == "/") and (
                    end_idx == len(remainder_lower) or remainder[end_idx] == "/"
                ):
                    vendor_root = root / remainder[:end_idx]
                    if vendor_root.is_dir() and len(sub_pattern) > best_pattern_len:
                        best_pattern_len = len(sub_pattern)
                        best_vendor_root = vendor_root
                search_pos = idx + 1
        if best_vendor_root is not None:
            return best_vendor_root

        # Check standard vendor markers
        file_path_lower = file_path.lower()
        for vendor_start, next_slash, _ in _iter_marker_matches(
            remainder_lower, VENDOR_MARKERS, require_subdir=True
        ):
            if self._is_non_vendor_prefix(file_path_lower[: remainder_offset + vendor_start]):
                continue
            vendor_root = root / remainder[:next_slash]
            if vendor_root.is_dir():
                return vendor_root

        return root if root.is_dir() else None

    def get_license_path(self, file_path: str, dependency: str = "") -> str:
        root = self.get_source_root(file_path, dependency)
        return " OR ".join(_find_matching_files(str(root), LICENSE_PATTERNS)) if root else ""

    def get_copyright_files(self, file_path: str) -> str:
        root = self.get_source_root(file_path)
        return " OR ".join(_find_matching_files(str(root), COPYRIGHT_PATTERNS)) if root else ""

    def get_source_url(self, dep: str, version: str = "") -> str:
        data = self.fetch_content.get(dep, {})
        repo, tag = data.get("git_repository", ""), data.get("git_tag", "")
        if not repo or not tag:
            return ""
        # Only return URL if version matches (or no version specified)
        if version and tag != version:
            return ""
        repo = repo.replace("${github_base_url}", "https://github.com").removesuffix(".git")
        return f"{repo}/tree/{tag}"
