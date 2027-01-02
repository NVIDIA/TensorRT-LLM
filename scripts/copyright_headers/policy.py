# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Path rules: the supported formats, the protected files, and the symbolic links."""

from __future__ import annotations

import functools
import os
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

# A format gives the comment marks, and the lines that must stay first in the file.
BATCH = "batch"
C = "c"
CMAKE = "cmake"
DOCKERFILE = "dockerfile"
MAKE = "make"
POWERSHELL = "powershell"
PYTHON = "python"
SHELL = "shell"
# A file name or a suffix selects the format. No other list of formats is necessary.
_FORMATS = {
    "CMakeLists.txt": CMAKE,
    "Containerfile": DOCKERFILE,
    "Dockerfile": DOCKERFILE,
    "Makefile": MAKE,
    ".bash": SHELL,
    ".bat": BATCH,
    ".c": C,
    ".cc": C,
    ".cmake": CMAKE,
    ".cmake.in": CMAKE,
    ".cpp": C,
    ".cu": C,
    ".cuh": C,
    ".dockerfile": DOCKERFILE,
    ".h": C,
    ".hpp": C,
    ".inl": C,
    ".js": C,
    ".mk": MAKE,
    ".ps1": POWERSHELL,
    ".py": PYTHON,
    ".pyi": PYTHON,
    ".sbatch": SHELL,
    ".sh": SHELL,
    ".slurm": SHELL,
}
_NO_SUFFIX = "no suffix"
# A file with no suffix is a script if its first line names one of these interpreters.
_SCRIPT = re.compile(rb"#![^\n]*[/ \t](?:(python)[\d.]*|(?:ba|da|k|z)?sh)(?:\s|\Z)")

# The licenses of files with an NVIDIA notice. A different license needs a review.
# The pattern `_APPROVED_TEXT` in `header.py` must agree with this list.
APPROVED_LICENSES = ("Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "MIT")

# In these directories, the C++ license check needs the full license text.
FULL_TEXT_DIRECTORIES = ("cpp/include", "cpp/tensorrt_llm")

# These files came from a different project, and most of them have a BSD license. Thus a person
# must confirm the license of a file with no header.
UNCONFIRMED_LICENSE_DIRECTORIES = ("triton_backend",)

# `LICENSE` puts these directories under the NVIDIA Software License Agreement.
SPECIAL_LICENSE_DIRECTORIES = (
    "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/lib",
    "cpp/tensorrt_llm/kernels/internal_cutlass_kernels",
    "cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/cubin",
    "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin",
    "cpp/tensorrt_llm/kernels/trtllmGenKernels/batchedGemm/trtllmGen_bmm_export/cubins",
    "cpp/tensorrt_llm/kernels/trtllmGenKernels/gemm/trtllmGen_gemm_export/cubins",
    "cpp/tensorrt_llm/kernels/trtllmGenKernels/gemmGatedAct/trtllmGen_gatedAct_export/cubins",
)
PRE_COMMIT_CONFIGURATION = ".pre-commit-config.yaml"
VENDOR_LOCK_NAME = "vendor_sources.lock.yaml"

CHECK = "check"
SCAN = "scan"
FIX = "fix"

# The path classes that are not a protected type.
APPROVED = "approved"
UNSUPPORTED_FORMAT = "unsupported-format"
EMPTY_FILE = "empty-file"
NOT_ON_DISK = "not-on-disk"


class PathError(ValueError):
    """A command cannot use a path."""


class PolicyError(ValueError):
    """A policy file has an incorrect form, or a form that the reader does not know."""


@dataclass(frozen=True)
class ProtectedType:
    """A type of file that some commands must not examine or change."""

    name: str
    # The message of a fix that refuses the file. It gives the cause and an action.
    refusal: str
    commands: Collection[str] = (CHECK, SCAN, FIX)


SPECIAL_LICENSE = ProtectedType(
    "special-license", "LICENSE gives its directory a different license. Get a review of the header"
)
GENERATED = ProtectedType("generated-output", "a tool generates the file. Change that tool")
GIT_LFS = ProtectedType("git-lfs", "Git LFS stores the file. Get a review of the header")
BINARY = ProtectedType("binary-file", "the file is a binary file. It needs no header")
SYMBOLIC_LINK = ProtectedType(
    "symbolic-link", "the path goes through a symbolic link. Name the target file"
)
# pre-commit applies this rule before it calls the check.
GLOBAL_EXCLUSION = ProtectedType(
    "global-exclusion",
    f"the key `exclude` of {PRE_COMMIT_CONFIGURATION} selects it. Get a review of the header",
    (SCAN, FIX),
)
SUBMODULE = ProtectedType(
    "submodule",
    "the file is in a submodule. Change it in the repository of the submodule",
    (SCAN, FIX),
)
VENDORED = ProtectedType(
    "vendored-source", "a vendor lock selects the file. Change it in the source project", (FIX,)
)


@dataclass(frozen=True)
class SourceFile:
    """One file that a command gets, and the start of its content."""

    path: str
    path_class: str
    data: bytes = b""
    # The message of a fix that refuses a protected file.
    refusal: str = ""


@dataclass(frozen=True)
class VendorTree:
    """The files that one entry of a vendor lock selects."""

    destination: str
    include: tuple[str, ...]

    def selects(self, path: str) -> bool:
        if not is_below(path, (self.destination,)):
            return False
        parts = PurePosixPath(path).relative_to(self.destination).parts
        return any(_agrees(parts, PurePosixPath(pattern).parts) for pattern in self.include)


@dataclass(frozen=True)
class PathRules:
    """The protected paths of one repository for one command."""

    command: str
    exclusion: re.Pattern[str] | None = None
    vendor_trees: tuple[VendorTree, ...] = ()
    submodules: tuple[str, ...] = ()
    attributes: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    def protected_type(self, path: str) -> ProtectedType | None:
        """Return the first protected type that applies to the path and to the command."""
        attributes = self.attributes.get(path, {})
        rules = (
            (SPECIAL_LICENSE, is_below(path, SPECIAL_LICENSE_DIRECTORIES)),
            (SUBMODULE, is_below(path, self.submodules)),
            (GLOBAL_EXCLUSION, self.exclusion is not None and self.exclusion.search(path)),
            (VENDORED, any(tree.selects(path) for tree in self.vendor_trees)),
            (GIT_LFS, attributes.get("filter") == "lfs"),
            (GENERATED, attributes.get("linguist-generated") in ("set", "true")),
        )
        for protected, applies in rules:
            if applies and self.command in protected.commands:
                return protected
        return None


def format_name(path: str) -> str:
    """Return a known file name, the suffix of a different file, or `no suffix`."""
    name = PurePosixPath(path).name
    # A name such as `Dockerfile.user` gives the purpose of the file after the period.
    stem = name.partition(".")[0]
    if _FORMATS.get(stem) == DOCKERFILE:
        return stem
    if name in _FORMATS:
        return name
    if name.endswith(".cmake.in"):
        return ".cmake.in"
    return PurePosixPath(path).suffix or _NO_SUFFIX


def find_format(path: str, data: bytes) -> str | None:
    """Return the format of a file, or None. Only a file with no suffix needs its content."""
    name = format_name(path)
    if name != _NO_SUFFIX:
        return _FORMATS.get(name)
    script = _SCRIPT.match(data)
    if script is None:
        return None
    return PYTHON if script[1] else SHELL


def find_symlink(path: Path, root: Path) -> Path | None:
    """Return the first symbolic link from a path up to the root directory, or None.

    The search includes the path and the root directory. Do not normalize the path before the
    search, because `..` after a symbolic link can go to a different directory.
    """
    for part in (path, *path.parents):
        if part.is_symlink():
            return part
        if part == root:
            break
    return None


def repository_path(argument: str, root: Path) -> str:
    """Return a path relative to the root directory, with `/` as the separator."""
    if ".." in Path(argument).parts and find_symlink(Path.cwd() / argument, root):
        raise PathError(f"{argument} goes through a symbolic link")
    path = Path(os.path.abspath(argument))
    if not path.is_relative_to(root):
        # A symbolic link above the root directory can give the root directory a second name.
        for parent in path.parents:
            if parent.exists() and parent.samefile(root):
                return path.relative_to(parent).as_posix()
        raise PathError(f"{argument} is not in the repository {root}")
    if path.is_dir() and not path.is_symlink():
        raise PathError(f"{argument} is a directory. Name the files")
    return path.relative_to(root).as_posix()


def is_below(path: str, directories: Collection[str]) -> bool:
    """Tell if one of the directories contains the path."""
    return any(path.startswith(f"{directory}/") for directory in directories)


def _agrees(parts: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    """Compare path components with a pattern. `**` agrees with zero or more components."""
    if not pattern:
        return not parts
    if pattern[0] == "**":
        return _agrees(parts, pattern[1:]) or (bool(parts) and _agrees(parts[1:], pattern))
    return bool(parts) and fnmatchcase(parts[0], pattern[0]) and _agrees(parts[1:], pattern[1:])


def _yaml_scalar(text: str) -> str:
    """Return the value of a YAML scalar on one line."""
    if text.startswith("'") and text.endswith("'") and len(text) > 1:
        return text[1:-1].replace("''", "'")
    if not text or text[0] in "'\">|&*!{[%@`#":
        raise PolicyError(f"cannot read the YAML value {text!r}")
    return text


def read_global_exclusion(text: str) -> re.Pattern[str] | None:
    """Return the pattern of the top-level key `exclude` in the pre-commit configuration."""
    match = re.search(r"^exclude:(.*)", text, re.MULTILINE)
    if match is None:
        return None
    try:
        return re.compile(_yaml_scalar(match.group(1).strip()))
    except re.error as error:
        raise PolicyError(f"the pattern of `exclude` is not valid: {error}") from error


def read_vendor_trees(text: str, lock_path: str) -> tuple[VendorTree, ...]:
    """Return the selections of a vendor lock. The vendor tools always write the same form."""
    scope = PurePosixPath(lock_path).parent.parent
    trees = []
    for entry in re.split(r"^  (?=\S)", text.partition("\nvendors:\n")[2], flags=re.MULTILINE)[1:]:
        destination = re.search(r"^    destination: (.+)$", entry, re.MULTILINE)
        include = re.search(r"^    include:\n((?:    - .+\n?)+)", entry, re.MULTILINE)
        if destination is None or include is None:
            raise PolicyError(f"cannot read an entry of {lock_path}")
        trees.append(
            VendorTree(
                destination=(scope / _yaml_scalar(destination.group(1))).as_posix(),
                include=tuple(
                    _yaml_scalar(line.removeprefix("    - "))
                    for line in include.group(1).splitlines()
                ),
            )
        )
    return tuple(trees)


@functools.lru_cache(maxsize=None)
def _has_symlink(directory: Path, root: Path) -> bool:
    return find_symlink(directory, root) is not None


def read_source(root: Path, path: str, rules: PathRules, limit: int) -> SourceFile:
    """Read the start of a file that can have a supported format, and find its path class."""
    if format_name(path) not in (*_FORMATS, _NO_SUFFIX):
        return SourceFile(path, UNSUPPORTED_FORMAT)
    location = root / path
    if location.is_symlink() or _has_symlink(location.parent, root):
        return SourceFile(path, SYMBOLIC_LINK.name, refusal=SYMBOLIC_LINK.refusal)
    try:
        with location.open("rb") as stream:
            data = stream.read(limit + 1)
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return SourceFile(path, NOT_ON_DISK)
    if find_format(path, data) is None:
        return SourceFile(path, UNSUPPORTED_FORMAT)
    protected = rules.protected_type(path)
    if protected is None and data.startswith(b"version https://git-lfs.github.com/spec/"):
        protected = GIT_LFS
    if protected is None and b"\0" in data:
        protected = BINARY
    if protected:
        return SourceFile(path, protected.name, data, protected.refusal)
    is_empty = not data.removeprefix(b"\xef\xbb\xbf").strip()
    return SourceFile(path, EMPTY_FILE if is_empty else APPROVED, data)
