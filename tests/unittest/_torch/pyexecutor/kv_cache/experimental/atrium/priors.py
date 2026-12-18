"""The workload priors a test passes when it turns on a feature that reads them (the age ladder, fork snapshots,
in-flight dedupe), from one place: the test workload's profile (deployments/facets/workload/test.toml: hand-set toy
values, fitted to no trace), read
through atrium/profiles/load.py (atrium/core/config.py PRIORS names each feature's), so a test that turns a feature on
passes them as a deployment does: by name, from its workload, never from a code default."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import PRIORS  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles.load import facet  # noqa: E402

WORKLOAD = facet("workload", "test")
POLICY, SERVICE = WORKLOAD.space("policy"), WORKLOAD.space("service")
#: the service's in-flight dedupe values (AtriumService keywords, flags of python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service)
DEDUPE = ("dedupe_wait_s", "dedupe_min_tokens", "dedupe_max_per_rank")


def of(*features) -> dict:
    """The test workload's priors (PolicyConfig fields) of these features (PRIORS: ladder, fork_snapshots)."""
    return {k: POLICY[k] for f in features for k in PRIORS[f]}


def sets(**switches) -> dict:
    """``switches`` (PolicyConfig / PathConfig fields by name, as --set) with the test workload's priors of every feature they
    turn on; a prior given in ``switches`` wins."""
    return dict(of(*(f for f in PRIORS if switches.get(f))), **switches)


def service(**kw) -> dict:
    """The service's in-flight dedupe values of the test workload (AtriumService keywords); ``kw`` wins."""
    return dict({k: SERVICE[k] for k in DEDUPE}, **kw)


def keys(*features, dedupe=False) -> list:
    """The simulator's keys (``k=v``) of these features' test-workload priors; with ``dedupe``, also the in-flight dedupe's
    shortest wait (the service's dedupe_min_tokens, the simulator's dedupe_min_tok)."""
    def text(v):
        return ",".join(text(x) for x in v) if isinstance(v, (list, tuple)) else str(v)

    out = [f"{k}={text(v)}" for k, v in of(*features).items()]
    return out + ([f"dedupe_min_tok={SERVICE['dedupe_min_tokens']}"] if dedupe else [])
