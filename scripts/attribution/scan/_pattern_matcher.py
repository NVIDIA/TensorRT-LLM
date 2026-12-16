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
        for yaml_file in sorted(metadata_dir.glob("*.yml")):
            if yaml_file.name.startswith("_"):
                continue
            try:
                with open(yaml_file) as f:
                    data = yaml.safe_load(f)
                deps = data.get("dependencies", [data] if "name" in data else [])
                for dep in deps:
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
            if any(
                comp_norm == m.rstrip("/") or comp_norm.endswith("/" + m.rstrip("/"))
                for m in VENDOR_MARKERS
            ):
                self._non_vendor_prefixes.add(comp_norm + "/")
            # Register vendored directory components so multi-segment patterns like
            # "_deps/grpc-src/third_party/address_sorting" satisfy has_unknown_vendor().
            for marker in VENDOR_MARKERS:
                idx = 0
                while (idx := comp_lower.find(marker, idx)) != -1:
                    if idx == 0 or comp_lower[idx - 1] == "/":
                        start = idx + len(marker)
                        end = comp_lower.find("/", start)
                        vendored_comp = comp_lower[start : end if end != -1 else None]
                        if vendored_comp:
                            self.known_names.add(vendored_comp)
                        idx = end if end != -1 else len(comp_lower)
                    else:
                        idx += 1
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
        except Exception as e:
            print(f"Warning: Error loading fetch_content.json: {e}", file=sys.stderr)

    def _add_project_root_pattern(self):
        """Add the project root directory as a path alias for tensorrt-llm.

        This automatically maps files under the project directory to tensorrt-llm,
        which is in IGNORED_DEPS and will be filtered from attribution output.
        """
        # Get project root (4 levels up: scan -> attribution -> scripts -> root)
        project_root = Path(__file__).resolve().parents[3]
        root_name = project_root.name
        self.path_aliases[f"{root_name}/cpp"] = "tensorrt-llm"
        self.path_aliases[f"{root_name}/tensorrt_llm"] = "tensorrt-llm"
        self.known_names.add(root_name.lower())

    def _is_known_fetchcontent_build_dir(self, path: str) -> bool:
        """Return True if path lies under a known FetchContent /_deps/<name>-build/ directory."""
        fc_build_match = re.search(r"(?:^|/)_deps/([^/]+-build)/", path)
        return bool(fc_build_match and fc_build_match.group(1).lower() in self.known_names)

    def match(self, file_path: str) -> Optional[DependencyMapping]:
        """Match file to dependency using patterns, path aliases, or library inference."""
        basename = os.path.basename(file_path)

        # Exact pattern match
        for key in [basename, file_path]:
            if key in self.patterns:
                dep = self.patterns[key]
                return DependencyMapping(
                    file_path=file_path,
                    dependency=dep,
                    version=self._get_version(dep, file_path),
                    strategy="pattern_match",
                )

        # FetchContent build directories (/_deps/<name>-build/) contain compiled
        # archives and host-specific CMake-generated headers, not upstream source
        # files; treat them as internal build artifacts (IGNORED_DEPS) rather than
        # letting nested third_party/ vendor_inference emit unversioned entries.
        if self._is_known_fetchcontent_build_dir(file_path):
            return DependencyMapping(
                file_path=file_path,
                dependency="tensorrt-llm",
                version=self._get_version("tensorrt-llm", file_path),
                confidence="medium",
                strategy="path_alias",
            )

        # Path alias match (rightmost match end wins; break ties by pattern length),
        # including vendor inference.
        parts = [p for p in file_path.split("/") if p]
        best_match, best_pos, best_len = None, -1, 0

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
                            strategy="path_alias",
                        )

        # Vendor inference: check if any vendor marker directory appears strictly
        # deeper than best match and precedes a subdirectory (not a leaf filename).
        # e.g., "deepgemm-src/third-party/cutlass/..." -> infer "cutlass"
        vendor_markers_no_slash = [m.rstrip("/") for m in VENDOR_MARKERS]
        for i, part in enumerate(parts):
            if part.lower() in vendor_markers_no_slash and i + 2 < len(parts):
                if i > best_pos:
                    inferred_dep = parts[i + 1]
                    if inferred_dep and not inferred_dep.startswith("."):
                        best_pos = i + 1
                        best_len = 2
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

        # Special cases
        return self._get_special_version(dep, file_path)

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
        parent_match = re.search(r"(?:^|/)_deps/([^/]+)-src/", file_path)
        cache_key = f"special:{dep}:{parent_match.group(1)}" if parent_match else f"special:{dep}"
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
            if parent_match:
                parent = parent_match.group(1)
                if parent in self.fetch_content:
                    version = self.fetch_content[parent].get("git_tag", "")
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

    def has_unknown_vendor(self, file_path: str) -> bool:
        """Check if file is in an unknown vendor or FetchContent directory."""
        path_lower = file_path.lower()
        if self._is_known_fetchcontent_build_dir(path_lower):
            return False
        for marker in [*VENDOR_MARKERS, "_deps/"]:
            idx = 0
            while (idx := path_lower.find(marker, idx)) != -1:
                if idx > 0 and path_lower[idx - 1] != "/":
                    idx += 1
                    continue
                start = idx + len(marker)
                end = path_lower.find("/", start)
                if end == -1:
                    # Leaf filename directly inside marker dir, not a vendored subdirectory.
                    break
                prefix_end = path_lower[:start]
                if any(
                    prefix_end == nv or prefix_end.endswith("/" + nv)
                    for nv in self._non_vendor_prefixes
                ):
                    idx = end
                    continue
                component = path_lower[start:end]
                if component and component not in self.known_names:
                    return True
                idx = end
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
        match = re.search(r"/_deps/([^/]+)-src/", file_path)
        if match:
            fc_dep_name = match.group(1).lower()
            root = Path(file_path[: match.end() - 1])
            remainder = file_path[match.end() :]
        else:
            # Try ExternalProject pattern: /<name>-build/
            match = re.search(r"/([^/]+-build)/", file_path)
            if match:
                root = Path(file_path[: match.end() - 1])
                remainder = file_path[match.end() :]
            else:
                return None

        remainder_lower = remainder.lower()

        # Check path_aliases that represent subdirectories (e.g., csrc/cutlass or
        # _deps/grpc-src/third_party/cares/cares). Longest matching subdirectory wins
        # over generic vendor markers.
        best_vendor_root: Optional[Path] = None
        best_pattern_len = -1
        for pattern in self.path_aliases:
            pattern_lower = pattern.lower().rstrip("/")
            if f"{pattern_lower}/" in self._non_vendor_prefixes:
                continue
            if pattern_lower.startswith("_deps/"):
                fc_sub = re.match(r"^_deps/([^/]+)-src/(.+)$", pattern_lower)
                if not fc_sub or fc_dep_name is None or fc_sub.group(1) != fc_dep_name:
                    continue
                sub_pattern = fc_sub.group(2)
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
        for marker in VENDOR_MARKERS:
            marker_prefix = marker.rstrip("/") + "/"
            search_pos = 0
            while (idx := remainder_lower.find(marker_prefix, search_pos)) != -1:
                if idx > 0 and remainder_lower[idx - 1] != "/":
                    search_pos = idx + 1
                    continue
                vendor_start = idx + len(marker_prefix)
                next_slash = remainder_lower.find("/", vendor_start)
                if next_slash == -1:
                    break
                abs_prefix_end = file_path_lower[: len(str(root)) + 1 + vendor_start]
                if any(
                    abs_prefix_end == nv or abs_prefix_end.endswith("/" + nv)
                    for nv in self._non_vendor_prefixes
                ):
                    search_pos = next_slash
                    continue
                vendor_path = remainder[:next_slash]
                vendor_root = root / vendor_path
                if vendor_root.is_dir():
                    return vendor_root
                search_pos = next_slash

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
        repo = repo.replace("${github_base_url}", "https://github.com").rstrip(".git")
        return f"{repo}/tree/{tag}"
