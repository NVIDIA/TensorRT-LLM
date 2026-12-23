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
"""The rs_fast / rs_e2 sources of ``kernels/split_sampler`` are plain files of the package.

* ``target_head.py`` embeds no source blob (no long string constant);
* every quoted ``#include`` of ``rsf/`` and ``e2/`` resolves in the directories their builds put on the include path;
* ``setup.py``'s package data ships every ``.cu`` / ``.cuh`` of both directories, and ``e2/`` is a package (its
  ``rs_mr.py`` ships as a module);
* the sources read no environment variable.

Source-level checks only: no torch, no GPU.
"""

import ast
import glob
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[9]
_M = (
    _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open/"
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
)
_SS = _M / "kernels/split_sampler"
_RSF = _SS / "rsf"
_E2 = _SS / "e2"
#: Each source directory and the directories its build adds to the include path (target_head._rsf_build,
#: rs_mr.build).
_INCLUDE_DIRS = {
    "rsf/rsx_b1.cu": [_RSF, _M / "ops/spec/_head_sampler"],
    "e2/rs_mr.cu": [_E2, _M / "kernels/rs_sampler"],
    "e2/rs_mr_kernels.cuh": [_E2, _M / "kernels/rs_sampler"],
}
_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def _require(path):
    if not path.exists():
        pytest.skip(f"{path} not in this tree")


def test_target_head_embeds_no_sources():
    path = _SS / "target_head.py"
    _require(path)
    tree = ast.parse(path.read_text())
    # A long run of base64 characters without spaces (docstrings have spaces).
    blob = re.compile(r"[A-Za-z0-9+/=]{512,}")
    embedded = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and blob.search(node.value)
    ]
    assert embedded == []
    names = {
        t.id
        for n in tree.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    assert not names & {"_RSF_SOURCES", "_E2_SOURCES", "_E2_SOURCE_MD5"}


@pytest.mark.parametrize("source", sorted(_INCLUDE_DIRS))
def test_quoted_includes_resolve(source):
    path = _SS / source
    _require(path)
    for name in _INCLUDE.findall(path.read_text()):
        hits = [d / name for d in [path.parent, *_INCLUDE_DIRS[source]] if (d / name).is_file()]
        assert hits, f'{source}: #include "{name}" not found'


def test_rsx_chain_includes_only_flashinfer():
    path = _RSF / "rsx_chain.cu"
    _require(path)
    assert _INCLUDE.findall(path.read_text()) == []


def _package_data_patterns():
    tree = ast.parse((_ROOT / "setup.py").read_text())
    patterns = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(t, ast.Name) and t.id == "package_data" for t in targets
            ) and isinstance(node.value, ast.List):
                patterns += [e.value for e in node.value.elts if isinstance(e, ast.Constant)]
    return patterns


def test_package_data_ships_the_sources():
    _require(_RSF)
    _require(_E2)
    if not (_ROOT / "setup.py").is_file():
        pytest.skip("setup.py not in this tree")
    shipped = set()
    for pattern in _package_data_patterns():
        shipped.update(
            Path(p).resolve()
            for p in glob.glob(str(_ROOT / "tensorrt_llm" / pattern), recursive=True)
        )
    sources = [p.resolve() for d in (_RSF, _E2) for p in d.iterdir() if p.suffix in (".cu", ".cuh")]
    assert len(sources) == 4
    missing = [str(p.relative_to(_SS)) for p in sources if p not in shipped]
    assert missing == []
    assert (_E2 / "__init__.py").is_file()


def test_sources_read_no_environment():
    _require(_RSF)
    _require(_E2)
    for path in [*_RSF.iterdir(), *_E2.iterdir()]:
        if path.suffix not in (".cu", ".cuh", ".py"):
            continue
        text = path.read_text()
        assert "getenv" not in text, path.name
        assert "os.environ" not in text, path.name
        for name in ("RS_MR_ARCH", "RS_MR_COMMON_DIR", "RSOPT_PDL"):
            assert name not in text, (path.name, name)
