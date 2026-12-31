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
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

__extra_import_path__ = ["~/scripts"]
import test_to_stage_mapping
from test_to_stage_mapping import StageQuery

pytestmark = pytest.mark.cpu_only

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
SCRIPTS_DIR = os.path.join(REPO_ROOT, 'scripts')
STAGE_CONFIG_JSON = os.path.join(REPO_ROOT, 'jenkins', 'scripts',
                                 'test_stage_configs.json')
GROOVY = os.path.join(REPO_ROOT, 'jenkins', 'L0_Test.groovy')
DB_DIR = os.path.join(REPO_ROOT, 'tests', 'integration', 'test_lists',
                      'test-db')

# Matches the literal "Stage-Name": ["platform", "yaml_file", ...] entries
# that test_to_stage_mapping.py used to regex-scan out of L0_Test.groovy
# directly, before jenkins/scripts/test_stage_configs.json became the single
# source of truth. Any stage still defined this way in Groovy bypasses the
# JSON file, so scripts/test_to_stage_mapping.py -- and this test -- would
# never see it.
_GROOVY_STAGE_RE = re.compile(
    r'"(?P<stage>[^"]+)"\s*:\s*\["[^"]+",\s*"(?P<yml>[^"]+)"'
    r'(?:,\s*(?:\d+|true|false))*\s*\]')

# Sampling configuration
MAX_SAMPLES = 10  # Small number for efficient testing
MIN_PATTERN_LENGTH = 3  # Minimum length for search patterns


@pytest.mark.parametrize('suffix', ['', '-{split}_of_8'])
def test_generated_stage_mapping(tmp_path: Path, suffix: str) -> None:
    """The mapping follows the actual split count rather than the eight-build cadence."""
    config = tmp_path / 'test_stage_configs.json'
    config.write_text(
        json.dumps({
            'configs': [{
                'name': f'GB300-PerfSanity-Post-Merge{suffix}',
                'arch': 'SBSA',
                'slurm': True,
                'platform': 'auto:gb300-x4',
                'testDB': 'perf_context',
                'splits': 3,
                'gpuCount': 4,
            }]
        }))
    stages, contexts = StageQuery._parse_stage_mapping(config, None, {})
    expected = [
        f'GB300-PerfSanity-Post-Merge-{k}' + ('_of_8' if suffix else '')
        for k in range(1, 4)
    ]
    assert stages == dict.fromkeys(expected, 'perf_context.yml')
    assert contexts == {'perf_context.yml': expected}


def test_single_shard_slot_name_is_not_suffixed(tmp_path: Path) -> None:
    """A single-shard stage already named -k_of_N keeps its name."""
    config = tmp_path / 'test_stage_configs.json'
    config.write_text(
        json.dumps({
            'configs': [{
                'name': 'GB300-PerfSanity-Post-Merge-4_of_4',
                'arch': 'SBSA',
                'slurm': True,
                'platform': 'auto:gb300-x4',
                'testDB': 'perf_context',
                'splits': 1,
            }]
        }))
    stages, _ = StageQuery._parse_stage_mapping(config, None, {})
    assert stages == {'GB300-PerfSanity-Post-Merge-4_of_4': 'perf_context.yml'}


def test_cbts_and_mapping_expand_the_same_stage_names(monkeypatch) -> None:
    """CBTS selects shards by name, so its expansion must match this script's.

    Covers the static splits and per-family overrides, including families
    that grow or shrink and the "{split}" and "-k_of_N" naming forms.
    """
    from cbts.blocks import parse_stages

    with open(STAGE_CONFIG_JSON) as f:
        specs = json.load(f)['configs']
    overrides = {}
    for spec in specs:
        if spec['splits'] > 1:
            overrides[spec['name']] = spec['splits'] + 2  # grow
        if '{split}' in spec['name'] and spec['splits'] == 1:
            overrides[spec['name']] = 3
    assert len(overrides) > 1
    shrunk = next(s for s in specs if s['splits'] > 2)
    overrides[shrunk['name']] = 1

    for counts in ({}, overrides):
        monkeypatch.setattr(test_to_stage_mapping,
                            '_dynamic_split_counts',
                            lambda *_a, _c=counts: _c)
        mapped = {
            stage
            for stage, _yml in StageQuery._expand_json_specs(
                STAGE_CONFIG_JSON, None, {})
        }
        parsed = set(
            parse_stages(Path(STAGE_CONFIG_JSON),
                         include_post_merge=True,
                         split_counts=counts))
        assert parsed == mapped


def _stage_backed_tests(stage_query: StageQuery) -> list[str]:
    """Return tests from YAML files that are wired to a Jenkins stage."""
    return sorted(test for test, mappings in stage_query.test_map.items()
                  if all(yml in stage_query.yaml_to_stages
                         for yml, _stage, _backend in mappings))


def test_stage_backed_tests_exclude_mixed_mappings() -> None:
    """A test in any unwired YAML is not a live-stage sampling candidate."""
    stage_query = SimpleNamespace(
        test_map={
            'mixed': [('l0_wired.yml', 'pre_merge', 'pytorch'),
                      ('perf.yml', 'post_merge', 'pytorch')],
            'wired': [('l0_wired.yml', 'pre_merge', 'pytorch')],
        },
        yaml_to_stages={'l0_wired.yml': ['L0-PyTorch']},
    )

    assert _stage_backed_tests(stage_query) == ['wired']


@pytest.fixture(scope="module")
def stage_query():
    """Fixture that provides a StageQuery instance."""
    return StageQuery(STAGE_CONFIG_JSON, DB_DIR)


@pytest.fixture(scope="module")
def sample_test_cases(stage_query: StageQuery) -> list[str]:
    """Fixture that samples tests backed by a live Jenkins stage."""
    all_tests = _stage_backed_tests(stage_query)
    if not all_tests:
        raise RuntimeError(
            "No tests are backed by a live Jenkins stage. Check that the "
            "Groovy stage map and test database reference the same YAML files.")

    # Return up to MAX_SAMPLES tests randomly selected
    if len(all_tests) <= MAX_SAMPLES:
        return all_tests

    return random.Random(0).sample(all_tests, MAX_SAMPLES)


@pytest.fixture(scope="module")
def sample_stages(stage_query: StageQuery) -> list[str]:
    """Fixture that provides sample stages from actual data."""
    all_stages = sorted(stage_query.stage_to_yaml)
    if not all_stages:
        raise RuntimeError(
            "No stages found in stage mapping. This indicates a configuration "
            "issue - either jenkins/scripts/test_stage_configs.json is not "
            "being parsed correctly, or it's missing/empty. Please check "
            "that the file exists and contains stage definitions in the "
            "expected format.")

    # Return up to MAX_SAMPLES stages randomly selected
    if len(all_stages) <= MAX_SAMPLES:
        return all_stages

    return random.Random(0).sample(all_stages, MAX_SAMPLES)


def test_data_availability(stage_query):
    """Test that we have basic data to work with."""
    assert stage_query.stage_to_yaml, "No stages found in Groovy file"
    assert stage_query.test_map, "No tests found in YAML files"

    # Display summary info
    print(f"\nTotal tests available: {len(stage_query.test_map)}")
    print(f"Total stages available: {len(stage_query.stage_to_yaml)}")
    print(f"Max samples configured: {MAX_SAMPLES}")


def test_all_stage_backed_tests_map(stage_query: StageQuery) -> None:
    """Every test in a Jenkins-wired YAML must resolve to a live stage."""
    stage_backed_tests = _stage_backed_tests(stage_query)
    assert stage_backed_tests, "No tests are backed by a live Jenkins stage"

    unmapped = [
        test for test in stage_backed_tests
        if not stage_query.tests_to_stages([test])
    ]
    assert not unmapped, \
        f"Stage-backed tests should map to at least one stage: {unmapped}"


def test_documented_stage_examples_are_live(stage_query):
    """Documented --stages examples must name stages that still exist in CI."""
    sources = [
        os.path.join(REPO_ROOT, 'docs', 'source', 'developer-guide',
                     'ci-overview.md'),
        os.path.join(SCRIPTS_DIR, 'test_to_stage_mapping.py'),
    ]

    checked = 0
    for path in sources:
        with open(path, 'r') as f:
            text = f.read()

        # Unwrap backslash continuations so wrapped commands read as one line,
        # then take the stage names each documented invocation passes.
        unwrapped = re.sub(r'\\+\s*\n\s*', ' ', text)
        for example in re.findall(r'test_to_stage_mapping\.py.*?--stages(.*)',
                                  unwrapped):
            # Brackets are matched, not skipped, so a stale ``[Post-Merge]``
            # spelling fails here instead of slipping through as two tokens.
            for name in re.findall(r'[\w\[\].-]+', example):
                if name.startswith('-'):
                    break  # start of the next option, not a stage name
                why = (f'{os.path.basename(path)} documents --stages {name}, '
                       'which ')
                assert name in stage_query.stage_to_yaml, \
                    why + f'is not a stage in {os.path.basename(STAGE_CONFIG_JSON)}'
                assert stage_query.stages_to_tests([name]), \
                    why + 'maps to no tests'
                checked += 1

    assert checked, 'Found no documented --stages examples to validate'


def test_groovy_literal_stage_maps_are_registered(stage_query):
    """Every literal stage->YAML entry left in Groovy must also be in the JSON.

    jenkins/L0_Test.groovy still has a handful of ``"Stage": ["platform",
    "yaml_file", ...]`` maps (e.g. multiNodesSBSAConfigs) that predate the
    move to jenkins/scripts/test_stage_configs.json. Those are only safe to
    keep as literals because every stage they define is *also* generated
    from the JSON file. If a future edit adds a new literal stage entry
    without registering it in the JSON, scripts/test_to_stage_mapping.py
    would silently never see it -- catch that here instead.
    """
    with open(GROOVY, 'r') as f:
        lines = f.readlines()

    unregistered = []
    for lineno, line in enumerate(lines, start=1):
        if line.lstrip().startswith('//'):
            continue
        m = _GROOVY_STAGE_RE.search(line)
        if not m:
            continue
        stage, yml = m.group('stage'), m.group('yml') + '.yml'
        if stage_query.stage_to_yaml.get(stage) != yml:
            unregistered.append(f'{GROOVY}:{lineno}: "{stage}": "{yml}"')

    assert not unregistered, (
        'Found stage(s) defined literally in jenkins/L0_Test.groovy that are '
        'missing (or mismatched) from jenkins/scripts/test_stage_configs.json:'
        '\n' + '\n'.join(unregistered))


def test_unknown_stage_reports_a_diagnostic(stage_query):
    """An unresolvable stage name must not be silently swallowed."""
    bogus = 'DGX_A100-Triton-Post-Merge-1'
    assert bogus not in stage_query.stage_to_yaml
    assert 'DGX_A100-PyTorch-Post-Merge-1' in stage_query.suggest_stages(bogus), \
        f"Expected the live DGX_A100 stage to be suggested for '{bogus}'"

    script = os.path.join(SCRIPTS_DIR, 'test_to_stage_mapping.py')
    proc = subprocess.run([sys.executable, script, '--stages', bogus],
                          stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,
                          timeout=60)
    assert not proc.stdout.strip(), 'Unknown stage should map to no tests'
    assert f'unknown stage: {bogus}' in proc.stderr.decode()


def test_known_stage_without_tests_is_reported(tmp_path):
    """A known stage that runs no tests stays visible alongside other stages."""
    # No live stage is currently empty, so build a minimal repo whose
    # ``empty`` stage maps to a YAML holding only post_merge tests.
    (tmp_path / 'jenkins' / 'scripts').mkdir(parents=True)
    (tmp_path / 'jenkins' / 'scripts' / 'test_stage_configs.json').write_text(
        json.dumps({
            'configs': [
                {
                    'name': 'Filled-PyTorch',
                    'arch': 'x86',
                    'slurm': False,
                    'platform': 'x',
                    'testDB': 'l0_filled',
                    'splits': 1
                },
                {
                    'name': 'Empty-PyTorch',
                    'arch': 'x86',
                    'slurm': False,
                    'platform': 'x',
                    'testDB': 'l0_empty',
                    'splits': 1
                },
            ]
        }))
    db_dir = tmp_path / 'tests' / 'integration' / 'test_lists' / 'test-db'
    db_dir.mkdir(parents=True)
    for name, stage in (('l0_filled', 'pre_merge'), ('l0_empty', 'post_merge')):
        (db_dir / f'{name}.yml').write_text(
            f'version: 0.0.1\n{name}:\n- condition:\n    terms:\n'
            f'      stage: {stage}\n      backend: pytorch\n'
            f'  tests:\n  - unittest/{name}.py\n')

    script = os.path.join(SCRIPTS_DIR, 'test_to_stage_mapping.py')
    proc = subprocess.run([
        sys.executable, script, '--repo-root',
        str(tmp_path), '--stages', 'Empty-PyTorch-1', 'Filled-PyTorch-1'
    ],
                          stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,
                          timeout=60)
    assert proc.stdout.decode().split() == ['unittest/l0_filled.py']
    assert 'no tests mapped to: Empty-PyTorch-1' in proc.stderr.decode()


def test_queries_match_orchestrator_in_both_directions(tmp_path: Path) -> None:
    """A test matches a stage if any registration allows its orchestrator."""
    config = tmp_path / 'stages.json'
    config.write_text(
        json.dumps({
            'configs': [
                dict(name=name, arch='x86', testDB='l0_shared', splits=1)
                for name in ('Shared-PyTorch', 'Shared-PyTorch-Ray')
            ]
        }))
    (tmp_path / 'l0_shared.yml').write_text(
        'l0_shared:\n'
        '- condition: {terms: {stage: pre_merge, backend: pytorch, orchestrator: mpi}}\n'
        '  tests: [mpi_only, both]\n'
        '- condition: {terms: {stage: pre_merge, backend: pytorch, orchestrator: ray}}\n'
        '  tests: [ray_only, both]\n'
        '- condition: {terms: {stage: pre_merge, backend: pytorch}}\n'
        '  tests: [common]\n')
    query = StageQuery(str(config), str(tmp_path))
    mpi = 'Shared-PyTorch-1'
    ray = 'Shared-PyTorch-Ray-1'
    assert query.tests_to_stages(['mpi_only']) == [mpi]
    assert query.tests_to_stages(['ray_only']) == [ray]
    for test in ('both', 'common'):
        assert query.tests_to_stages([test]) == [mpi, ray]
    assert query.stages_to_tests([mpi]) == ['both', 'common', 'mpi_only']
    assert query.stages_to_tests([ray]) == ['both', 'common', 'ray_only']


def test_dynamic_split_sizing_from_durations(tmp_path):
    """Splits are sized from .test_durations using per-family block matching."""
    (tmp_path / 'jenkins' / 'scripts').mkdir(parents=True)
    (tmp_path / 'jenkins' / 'scripts' / 'test_stage_configs.json').write_text(
        json.dumps({
            'configs': [
                {
                    'name': 'Solo-PyTorch',
                    'arch': 'x86',
                    'slurm': False,
                    'platform': 'x',
                    'testDB': 'l0_solo',
                    'splits': 1  # hardcoded fallback; overridden below
                },
                # Share testDB l0_shared, but told apart at CI-run time by
                # stage-name keyword filtering (auto_trigger/orchestrator),
                # same as the real DGX_H100-4_GPUs-PyTorch-{DeepSeek,Ray}
                # families -- each is still sized from only its own matching
                # block, not the whole shared testDB.
                {
                    'name': 'Shared-DeepSeek-PyTorch',
                    'arch': 'x86',
                    'slurm': False,
                    'platform': 'x',
                    'testDB': 'l0_shared',
                    'splits': 1
                },
                {
                    'name': 'Shared-Ray-PyTorch',
                    'arch': 'x86',
                    'slurm': False,
                    'platform': 'x',
                    'testDB': 'l0_shared',
                    'splits': 1
                },
            ]
        }))
    db_dir = tmp_path / 'tests' / 'integration' / 'test_lists' / 'test-db'
    db_dir.mkdir(parents=True)
    (db_dir / 'l0_solo.yml').write_text(
        'version: 0.0.1\nl0_solo:\n- condition:\n    terms:\n'
        '      stage: pre_merge\n      backend: pytorch\n'
        '  tests:\n  - unittest/l0_solo_a.py\n  - unittest/l0_solo_b.py\n'
        '  - unittest/l0_solo_c.py\n')
    (db_dir / 'l0_shared.yml').write_text(
        'version: 0.0.1\nl0_shared:\n'
        '- condition:\n    terms:\n'
        '      stage: pre_merge\n      backend: pytorch\n'
        '      auto_trigger: deepseek\n'
        '  tests:\n  - unittest/l0_shared_deepseek_a.py\n'
        '  - unittest/l0_shared_deepseek_b.py\n'
        '  - unittest/l0_shared_deepseek_c.py\n'
        '- condition:\n    terms:\n'
        '      stage: pre_merge\n      backend: pytorch\n'
        '      orchestrator: ray\n'
        '  tests:\n  - unittest/l0_shared_ray_a.py\n')
    durations_path = tmp_path / 'tests' / 'integration' / 'defs' / '.test_durations'
    durations_path.parent.mkdir(parents=True)
    # 9000s (2.5h) total for l0_solo and for the DeepSeek block (> 2 * 1h
    # target) over three tests each -> 3 shards each; the Ray block is well
    # under target -> stays at 1 shard.
    durations_path.write_text(
        json.dumps({
            'unittest/l0_solo_a.py': 3000.0,
            'unittest/l0_solo_b.py': 3000.0,
            'unittest/l0_solo_c.py': 3000.0,
            'unittest/l0_shared_deepseek_a.py': 3000.0,
            'unittest/l0_shared_deepseek_b.py': 3000.0,
            'unittest/l0_shared_deepseek_c.py': 3000.0,
            'unittest/l0_shared_ray_a.py': 100.0,
        }))

    query = StageQuery(
        str(tmp_path / 'jenkins' / 'scripts' / 'test_stage_configs.json'),
        str(db_dir), str(durations_path))
    solo_shards = sorted(s for s in query.stage_to_yaml
                         if s.startswith('Solo-PyTorch-'))
    assert solo_shards == ['Solo-PyTorch-1', 'Solo-PyTorch-2', 'Solo-PyTorch-3']

    deepseek_shards = sorted(s for s in query.stage_to_yaml
                             if s.startswith('Shared-DeepSeek-PyTorch-'))
    assert deepseek_shards == [
        'Shared-DeepSeek-PyTorch-1', 'Shared-DeepSeek-PyTorch-2',
        'Shared-DeepSeek-PyTorch-3'
    ]

    ray_shards = sorted(s for s in query.stage_to_yaml
                        if s.startswith('Shared-Ray-PyTorch-'))
    assert ray_shards == ['Shared-Ray-PyTorch-1']


def test_dynamic_split_sizing_normalizes_directive_suffixes(tmp_path):
    """A directive suffix on a YAML entry must not defeat duration lookup.

    A `TIMEOUT (n)`/`ISOLATION` suffix in the raw YAML entry must be
    stripped before matching: .test_durations is keyed by the bare pytest
    node id, while block.tests carries the raw YAML entry verbatim.
    """
    (tmp_path / 'jenkins' / 'scripts').mkdir(parents=True)
    (tmp_path / 'jenkins' / 'scripts' / 'test_stage_configs.json').write_text(
        json.dumps({
            'configs': [{
                'name': 'Directive-PyTorch',
                'arch': 'x86',
                'slurm': False,
                'platform': 'x',
                'testDB': 'l0_directive',
                'splits': 1  # hardcoded fallback; overridden below
            }]
        }))
    db_dir = tmp_path / 'tests' / 'integration' / 'test_lists' / 'test-db'
    db_dir.mkdir(parents=True)
    (db_dir / 'l0_directive.yml').write_text(
        'version: 0.0.1\nl0_directive:\n- condition:\n    terms:\n'
        '      stage: pre_merge\n      backend: pytorch\n'
        '  tests:\n'
        '  - unittest/test_directive_a.py::test_a TIMEOUT (180)\n'
        '  - unittest/test_directive_b.py::test_b ISOLATION\n'
        '  - unittest/test_directive_c.py::test_c\n')
    durations_path = tmp_path / 'tests' / 'integration' / 'defs' / '.test_durations'
    durations_path.parent.mkdir(parents=True)
    # Keyed by the bare node id (as pytest-split writes it), not the raw YAML
    # entry. An unrelated, much cheaper test is mixed in so a failed lookup
    # (falling back to the global average) yields a visibly smaller split
    # count than the correct one, rather than accidentally matching anyway.
    durations_path.write_text(
        json.dumps({
            'unittest/test_directive_a.py::test_a': 4500.0,
            'unittest/test_directive_b.py::test_b': 4500.0,
            'unittest/test_directive_c.py::test_c': 10.0,
            'unittest/unrelated.py::test_cheap': 10.0,
        }))

    query = StageQuery(
        str(tmp_path / 'jenkins' / 'scripts' / 'test_stage_configs.json'),
        str(db_dir), str(durations_path))
    shards = sorted(s for s in query.stage_to_yaml
                    if s.startswith('Directive-PyTorch-'))
    # 4500 + 4500 + 10 = 9010s over three tests -> ceil(9010 / 3600) = 3
    # shards. Without normalization the two heavy entries would miss
    # .test_durations and fall back to the global average (~2255s each),
    # giving only 2 shards.
    assert shards == [
        'Directive-PyTorch-1', 'Directive-PyTorch-2', 'Directive-PyTorch-3'
    ]


def _dynamic_shards(tmp_path: Path,
                    name: str,
                    entries: list,
                    durations: dict,
                    max_splits=None,
                    stage_durations=None) -> list:
    """Shard names StageQuery sizes for one single-family stage."""
    (tmp_path / 'jenkins' / 'scripts').mkdir(parents=True)
    config = tmp_path / 'jenkins' / 'scripts' / 'test_stage_configs.json'
    config.write_text(
        json.dumps({
            'configs': [{
                'name': name,
                'arch': 'x86',
                'slurm': False,
                'platform': 'x',
                'testDB': 'l0_sizing',
                'splits': 1,  # hardcoded fallback; overridden by sizing
                **({
                    'maxSplits': max_splits
                } if max_splits else {})
            }]
        }))
    db_dir = tmp_path / 'tests' / 'integration' / 'test_lists' / 'test-db'
    db_dir.mkdir(parents=True)
    (db_dir / 'l0_sizing.yml'
     ).write_text('version: 0.0.1\nl0_sizing:\n- condition:\n    terms:\n'
                  '      stage: pre_merge\n      backend: pytorch\n  tests:\n' +
                  ''.join(f'  - {e}\n' for e in entries))
    durations_path = tmp_path / 'tests' / 'integration' / 'defs' / '.test_durations'
    durations_path.parent.mkdir(parents=True)
    durations_path.write_text(json.dumps(durations))
    stage_path = None
    if stage_durations is not None:
        stage_path = durations_path.parent / '.test_durations_by_stage'
        stage_path.write_text(json.dumps(stage_durations))
    query = StageQuery(str(config), str(db_dir), str(durations_path),
                       str(stage_path) if stage_path else None)
    return sorted(s for s in query.stage_to_yaml if s.startswith(f'{name}-'))


def test_dynamic_split_sizing_sums_subtree_durations(tmp_path):
    """An entry absent from .test_durations is costed by its subtree.

    CBTS sizing (cbts.blocks.estimate_entries_duration) falls back from an
    exact node-id to the sum of the node ids under the entry's target, and
    this script must size the same way. The file-level entry below has only
    parametrized children in .test_durations: exact-only lookup would price
    it at the global average (~1670s -> 1 shard) instead of its children.
    """
    shards = _dynamic_shards(
        tmp_path, 'Subtree-PyTorch', ['unittest/test_sub.py -k "param"'], {
            'unittest/test_sub.py::test_p[a]': 2500.0,
            'unittest/test_sub.py::test_p[b]': 2500.0,
            'unittest/unrelated.py::test_cheap': 10.0,
        })
    # 2500 + 2500 = 5000s -> ceil(5000 / 3600) = 2 shards.
    assert shards == ['Subtree-PyTorch-1', 'Subtree-PyTorch-2']


def test_dynamic_split_sizing_prefers_exact_key_with_options(tmp_path):
    """A .test_durations key that keeps -k options wins over its subtree.

    The exact key is the precise cost of the entry; stripping the options
    first would drop to the cheaper subtree decoy under the bare node id.
    """
    entry = 'unittest/test_k.py::test_k -k "a"'
    other = 'unittest/test_other.py::test_other'
    shards = _dynamic_shards(
        tmp_path, 'ExactK-PyTorch', [entry, other], {
            entry: 4500.0,
            other: 10.0,
            'unittest/test_k.py::test_k[zzz]': 100.0,
            'unittest/unrelated.py::test_cheap': 10.0,
        })
    # 4500 + 10 = 4510s over two tests -> ceil(4510 / 3600) = 2 shards (the
    # 100s decoy would give 1).
    assert shards == ['ExactK-PyTorch-1', 'ExactK-PyTorch-2']


def test_dynamic_split_sizing_prefers_stage_family_durations(tmp_path):
    """A family's .test_durations_by_stage records win over .test_durations.

    The shared file prices the entry at 100s (1 shard); the family's own runs
    took 4500s (2 shards). Another family's records must not apply.
    """
    entry = 'unittest/test_fam.py::test_fam'
    other = 'unittest/test_fam_other.py::test_other'
    entries = [entry, other]
    durations = {
        entry: 100.0,
        other: 10.0,
        'unittest/unrelated.py::test_cheap': 10.0
    }
    own = _dynamic_shards(tmp_path / 'own',
                          'Fam-PyTorch',
                          entries,
                          durations,
                          stage_durations={'Fam-PyTorch': {
                              entry: 4500.0
                          }})
    assert own == ['Fam-PyTorch-1', 'Fam-PyTorch-2']
    elsewhere = _dynamic_shards(
        tmp_path / 'elsewhere',
        'Fam-PyTorch',
        entries,
        durations,
        stage_durations={'Other-PyTorch': {
            entry: 4500.0
        }})
    assert elsewhere == ['Fam-PyTorch-1']


def test_dynamic_split_sizing_keeps_one_shard_for_a_single_test(tmp_path):
    """A family never gets more shards than tests: the extra shard would run nothing."""
    entry = 'unittest/test_one.py::test_one TIMEOUT (180)'
    shards = _dynamic_shards(tmp_path, 'One-PyTorch', [entry],
                             {'unittest/test_one.py::test_one': 4200.0})
    # 4200s alone would be ceil(4200 / 3600) = 2 shards.
    assert shards == ['One-PyTorch-1']


def test_dynamic_split_sizing_caps_shards_at_recorded_subtree(tmp_path):
    """A directory entry counts as the tests recorded under it."""
    shards = _dynamic_shards(
        tmp_path, 'Tree-PyTorch', ['unittest/tree/'], {
            'unittest/tree/test_a.py::test_a': 5000.0,
            'unittest/tree/test_b.py::test_b': 5000.0,
        })
    # 10000s would be 3 shards, but only two tests are recorded.
    assert shards == ['Tree-PyTorch-1', 'Tree-PyTorch-2']


def test_dynamic_split_sizing_does_not_cap_unrecorded_entries(tmp_path):
    """An entry absent from .test_durations may stand for many tests: no cap."""
    shards = _dynamic_shards(tmp_path, 'Unknown-PyTorch', ['unittest/new_dir/'],
                             {'unittest/unrelated.py::test_big': 10000.0})
    # The unrecorded entry costs the 10000s average -> 3 shards.
    assert shards == [
        'Unknown-PyTorch-1', 'Unknown-PyTorch-2', 'Unknown-PyTorch-3'
    ]


def test_dynamic_split_sizing_falls_back_to_shared_durations(tmp_path):
    """A test the family did not record is priced from .test_durations."""
    recorded = 'unittest/test_rec.py::test_rec'
    missing = 'unittest/test_miss.py::test_miss'
    shards = _dynamic_shards(
        tmp_path,
        'Mixed-PyTorch', [recorded, missing], {
            recorded: 10.0,
            missing: 3000.0,
        },
        stage_durations={'Mixed-PyTorch': {
            recorded: 1000.0
        }})
    # 1000 (family) + 3000 (shared) = 4000s -> ceil(4000 / 3600) = 2 shards.
    assert shards == ['Mixed-PyTorch-1', 'Mixed-PyTorch-2']


def test_dynamic_split_sizing_matches_blocks_on_cpu_arch(tmp_path):
    """A block conditioned on `cpu` counts only toward the arch it runs on.

    Sizing must build a family's mako with the same `cpu` value CBTS gives its
    shards (cbts.blocks.stage_mako). Without it the `cpu: x86_64` block below
    also counts toward the SBSA family, which then gets an extra shard.
    """
    (tmp_path / 'jenkins' / 'scripts').mkdir(parents=True)
    config = tmp_path / 'jenkins' / 'scripts' / 'test_stage_configs.json'
    config.write_text(
        json.dumps({
            'configs': [{
                'name': f'Cpu{arch}-Generic',
                'arch': arch,
                'slurm': False,
                'platform': 'x',
                'testDB': 'l0_cpu_arch',
                'splits': 1,
            } for arch in ('x86', 'SBSA')]
        }))
    db_dir = tmp_path / 'tests' / 'integration' / 'test_lists' / 'test-db'
    db_dir.mkdir(parents=True)
    (db_dir / 'l0_cpu_arch.yml').write_text(
        'version: 0.0.1\nl0_cpu_arch:\n'
        '- condition:\n    terms:\n'
        '      stage: pre_merge\n      backend: generic\n'
        '  tests:\n  - unittest/common.py\n'
        '- condition:\n    wildcards:\n      cpu: x86_64\n    terms:\n'
        '      stage: pre_merge\n      backend: generic\n'
        '  tests:\n  - unittest/x86_only.py\n')
    durations_path = tmp_path / 'tests' / 'integration' / 'defs' / '.test_durations'
    durations_path.parent.mkdir(parents=True)
    durations_path.write_text(
        json.dumps({
            'unittest/common.py': 1000.0,
            'unittest/x86_only.py': 5000.0,
        }))
    query = StageQuery(str(config), str(db_dir), str(durations_path))

    def shards(family):
        return sorted(s for s in query.stage_to_yaml
                      if s.startswith(f'{family}-Generic-'))

    # x86 runs both blocks: 6000s -> 2 shards. SBSA skips the x86-only block:
    # 1000s -> 1 shard.
    assert shards('Cpux86') == ['Cpux86-Generic-1', 'Cpux86-Generic-2']
    assert shards('CpuSBSA') == ['CpuSBSA-Generic-1']


@pytest.mark.parametrize(
    "max_splits,expected_shards",
    [
        (None, 10),  # no maxSplits: only the global fallback cap (16)
        (16, 10),  # a 1-GPU family: within its cap
        (4, 4),  # a 4-GPU family
        (2, 2),  # an 8-GPU family
        (1, 1),  # a family of 16 or more GPUs per shard
    ])
def test_dynamic_split_sizing_caps_family_shards(tmp_path, max_splits,
                                                 expected_shards):
    """A family never gets more shards than its own `maxSplits`."""
    # Ten 3600s tests would otherwise be ceil(36000 / 3600) = 10 shards.
    shards = _dynamic_shards(
        tmp_path,
        'Capped-PyTorch', ['unittest/test_big.py'],
        {f'unittest/test_big.py::test_{i}': 3600.0
         for i in range(10)},
        max_splits=max_splits)
    assert len(shards) == expected_shards


def test_stage_configs_declare_max_splits():
    """Every family declares a positive integer `maxSplits` of its own."""
    with open(STAGE_CONFIG_JSON) as f:
        configs = json.load(f)['configs']
    for spec in configs:
        max_splits = spec.get('maxSplits')
        assert isinstance(max_splits, int) and max_splits >= 1, spec['name']


@pytest.mark.parametrize("direction",
                         ["test_to_stage", "stage_to_test", "roundtrip"])
def test_bidirectional_mapping_consistency(stage_query, sample_test_cases,
                                           sample_stages, direction):
    """Test mapping consistency in both directions with roundtrip validation."""
    if direction == "test_to_stage":
        if not sample_test_cases:
            pytest.skip("No test cases available")

        for test_case in sample_test_cases:
            stages = stage_query.tests_to_stages([test_case])

            # Verify all returned stages are valid
            for stage in stages:
                assert stage in stage_query.stage_to_yaml, \
                    f"Invalid stage '{stage}' for test '{test_case}'"

            # Check mapping consistency: stage references should be valid
            mappings = stage_query.test_map[test_case]
            for yaml_file, stage_type, backend in mappings:
                assert yaml_file in stage_query.yaml_to_stages, \
                    f"Test {test_case} references invalid YAML {yaml_file}"

    elif direction == "stage_to_test":
        if not sample_stages:
            pytest.skip("No stages available")

        for stage in sample_stages:
            tests = stage_query.stages_to_tests([stage])
            # Verify returned tests are valid
            for test in tests:
                assert test in stage_query.test_map, \
                    f"Invalid test '{test}' for stage '{stage}'"

            # Check YAML consistency
            yaml_file = stage_query.stage_to_yaml[stage]
            assert yaml_file in stage_query.yaml_to_stages, \
                f"Stage {stage} references YAML {yaml_file} that doesn't exist"

    elif direction == "roundtrip":
        if not sample_test_cases:
            pytest.skip("No test cases available")

        for test_case in sample_test_cases:
            # Map test to stages
            stages = stage_query.tests_to_stages([test_case])
            if not stages:
                continue  # Skip tests that don't map to stages

            # Map stages back to tests
            back_mapped_tests = stage_query.stages_to_tests(stages)
            assert test_case in back_mapped_tests, \
                f"Roundtrip failed for '{test_case}'"


def test_search_functionality(stage_query, sample_test_cases):
    """Test search functionality using sample test cases."""
    if not sample_test_cases:
        pytest.skip("No test cases available")

    # Test with first sample only to keep it efficient
    test_case = sample_test_cases[0]

    # Extract search pattern from test name
    if '::' in test_case:
        # Use function name as search pattern
        pattern = test_case.split('::')[-1].split('[')[0]
    else:
        # Use file name as search pattern
        pattern = test_case.split('/')[-1].split('.')[0]

    if len(pattern) < MIN_PATTERN_LENGTH:
        pytest.skip(f"Pattern '{pattern}' too short")

    found_tests = stage_query.search_tests(pattern)
    assert test_case in found_tests, \
        f"Search for '{pattern}' should find '{test_case}'"


@pytest.mark.parametrize('file_format', ['txt', 'yml'])
def test_cli_functionality(tmp_path, stage_query, sample_test_cases,
                           file_format):
    """Test CLI functionality with sample data."""
    # Use the first sample that maps to at least one stage (some test-db
    # files, e.g. multi-node perf-sanity lists, have no L0 stage).
    test_case = next(
        (t for t in sample_test_cases if stage_query.tests_to_stages([t])),
        None)
    if test_case is None:
        pytest.skip("No sampled test maps to any stage")

    test_file = tmp_path / f'sample_tests.{file_format}'
    if file_format == 'txt':
        test_file.write_text(f'{test_case}\n')
    else:  # yml
        test_file.write_text(f'- {test_case}\n')

    script = os.path.join(SCRIPTS_DIR, 'test_to_stage_mapping.py')
    cmd = [sys.executable, script, '--test-list', str(test_file)]
    output = subprocess.check_output(cmd)
    lines = output.decode().strip().splitlines()

    # Should return at least one stage
    assert lines, f"No stages returned for test '{test_case}'"


def test_backend_filtering_consistency(stage_query):
    """Test that tests only map to stages matching their backend."""
    # Discover all backends and collect sample tests for each
    backend_to_tests = defaultdict(list)
    all_backends = set()

    for test_name, mappings in stage_query.test_map.items():
        for yml, stage_type, backend in mappings:
            if backend and backend.strip():  # Only consider non-empty backends
                backend_clean = backend.strip()
                all_backends.add(backend_clean)
                backend_to_tests[backend_clean].append(test_name)

    # Test each backend (limit samples for efficiency)
    for backend in sorted(all_backends):
        if not backend_to_tests[backend]:
            continue

        # Get sample tests for this backend (up to MAX_SAMPLES)
        sample_tests = backend_to_tests[backend][:MAX_SAMPLES]

        print(f"\nTesting backend '{backend}' with "
              f"{len(sample_tests)} sample tests")

        for test_name in sample_tests:
            stages = stage_query.tests_to_stages([test_name])

            if not stages:
                continue  # Skip tests that don't map to any stages

            # Check that test maps to at least one stage matching its backend
            found_matching_stage = False
            for stage in stages:
                # Check if stage name contains the backend identifier
                if backend.upper() in stage.upper():
                    found_matching_stage = True
                    break

            assert found_matching_stage, \
                f"Test '{test_name}' with backend '{backend}' should map to " \
                f"at least one stage containing '{backend.upper()}', " \
                f"but got stages: {stages}"

            # Check that test does NOT map to stages of backends it is not
            # declared under (tests may legitimately be listed under several
            # backends across test-db files).
            declared_backends = {
                b.strip()
                for _, _, b in stage_query.test_map[test_name]
                if b and b.strip()
            }
            other_backends = all_backends - declared_backends
            for stage in stages:
                stage_upper = stage.upper()
                for other_backend in other_backends:
                    other_upper = other_backend.upper()
                    if (other_upper in stage_upper
                            and backend.upper() not in stage_upper):
                        assert False, \
                            f"Test '{test_name}' with backend '{backend}' " \
                            f"incorrectly maps to '{other_backend}' " \
                            f"stage '{stage}'"

    # Test stage-to-tests mapping consistency
    for stage_name in list(stage_query.stage_to_yaml.keys())[:MAX_SAMPLES]:
        tests = stage_query.stages_to_tests([stage_name])

        # a stage should have at least one test
        assert tests, f"Stage '{stage_name}' has no tests"

        # Determine expected backend(s) from stage name
        stage_upper = stage_name.upper()
        expected_backends = set()
        for backend in all_backends:
            if backend.upper() in stage_upper:
                expected_backends.add(backend)

        assert expected_backends, \
            f"Stage '{stage_name}' must indicate a backend"

        # Sample a few tests from this stage
        sample_stage_tests = tests[:MAX_SAMPLES]

        for test_name in sample_stage_tests:
            assert test_name in stage_query.test_map, \
                f"Test '{test_name}' not found in test_map"

            # Get backends for this test
            test_backends = set()
            for yml, stage_type, backend in stage_query.test_map[test_name]:
                if backend and backend.strip():
                    test_backends.add(backend.strip())

            # If test has explicit backends, they should match stage backends
            if test_backends:
                common_backends = test_backends & expected_backends
                assert common_backends or not test_backends, \
                    f"Stage '{stage_name}' expects backends " \
                    f"{expected_backends} but contains test '{test_name}' " \
                    f"with backends {test_backends}"

    print(f"\nBackend filtering test completed for {len(all_backends)} "
          f"backends: {sorted(all_backends)}")
