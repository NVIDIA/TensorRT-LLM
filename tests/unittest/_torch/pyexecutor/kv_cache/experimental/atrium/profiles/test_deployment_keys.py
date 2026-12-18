"""Every deployment key of the repository (deployments/keys), checked as a key: the checks a per-combination folder
used to carry for one combination, now for each key.

- A key resolves to atrium's own settings only: PolicyConfig and PathConfig fields, service flags and atrium's rank
  variables. The engine's configuration is its launch recipe's.
- Every rank variable a key sets has a reader in the adapter or the platform code its processes run (the host
  memory sizing): a typo or a removed switch fails here, not on hardware.
- A key's service values are flags of the service and parse, as the service applies them (--profile KEY).

The engine contract of a key's servers (multi-turn conversations resuming where the previous turn ended, the
directory's view equal to the engines') runs per capability class in tests/contract/test_engine_contract.py, the
one-GPU servers of a DWDP context node included.
"""
import glob
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles import Resolver  # noqa: E402
from vendored import LAUNCHER_PATH  # noqa: E402

KEYS = [str(k) for k in Resolver().keys()]
#: the engine's own switch that loads atrium's hooks (the engine reads it, the adapter does not)
ENGINE_READ = {"TRTLLM_ATRIUM"}


def adapter_source():
    """The source a TensorRT-LLM rank process runs atrium from: the adapter and the platform code it calls."""
    paths = sorted(glob.glob(os.path.join(LAUNCHER_PATH, "atrium", "adapters", "trtllm", "*.py"))
                   + glob.glob(os.path.join(LAUNCHER_PATH, "atrium", "platform", "*.py")))
    return "".join(open(p).read() for p in paths)


def read(name, src):
    """``name`` is read: quoted in the source, or built from a quoted stem and a quoted suffix (the reserve's stem +
    "_WORKER")."""
    stem, _, suffix = name.rpartition("_")
    return f'"{name}"' in src or (bool(stem) and f'"{stem}"' in src and f'"_{suffix}"' in src)


def test_there_are_keys():
    assert "trtllm/muse-spark-nvfp4/gb300-nvl72/dep4/dep16/test" in KEYS and len(KEYS) >= 4


@pytest.mark.parametrize("key", KEYS)
def test_a_key_resolves_to_atriums_settings_only(key):
    p = Resolver().resolve(key)
    for name in p.values:
        head, _, rest = name.partition(".")
        assert head in ("policy", "path", "service") or (head in ("ctx", "gen") and rest.startswith("rank.")), name


@pytest.mark.parametrize("key", KEYS)
def test_every_rank_variable_a_key_sets_is_read_by_the_adapter(key):
    src = adapter_source()
    names = {n.split(".", 2)[2] for n in Resolver().resolve(key).values if n.split(".")[1:2] == ["rank"]}
    unknown = sorted(n for n in names - ENGINE_READ if not read(n, src))
    assert not unknown, f"{key}: {unknown} not read by atrium/adapters/trtllm or atrium/platform (a typo, or a removed " \
                        "switch)"


@pytest.mark.parametrize("key", KEYS)
def test_a_keys_service_values_are_flags_that_parse(key):
    pytest.importorskip("msgpack")
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import settings
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.main import parser

    ap = parser()
    argv = ["--expect", "1", "--profile", key]
    a = ap.parse_args(argv)
    sets, lines = settings.resolve(ap, a, argv)
    assert lines and all(not line.startswith("profile:") or "values" in line for line in lines)
