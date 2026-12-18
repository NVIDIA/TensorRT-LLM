"""One key space: a deployment key names the silicon profiles its roles use (atrium/profiles/key.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles.key import Key, ProfileRef, silicon_key  # noqa: E402


def test_a_deployment_key_names_its_roles_profiles():
    k = Key.parse("trtllm/muse-spark-nvfp4/gb300-nvl72/dwdp8/dep16/test")
    assert silicon_key(k, "ctx", "trtllm-kvpool") == "trtllm-kvpool/muse-spark-nvfp4/gb300-nvl72/ctx-dwdp8"
    assert silicon_key(k, "gen", "trtllm") == "trtllm/muse-spark-nvfp4/gb300-nvl72/gen-dep16"
    with pytest.raises(ValueError):
        silicon_key(k, "gen", "sglang")  # (another engine's build)
    with pytest.raises(ValueError):
        silicon_key(k, "decode", "trtllm")


def test_a_profile_ref_round_trips():
    r = ProfileRef.parse("trtllm-kvpool/muse-spark-nvfp4/gb300-nvl72/gen-dep16@3")
    assert (r.key, r.version) == ("trtllm-kvpool/muse-spark-nvfp4/gb300-nvl72/gen-dep16", 3)
    assert str(r) == "trtllm-kvpool/muse-spark-nvfp4/gb300-nvl72/gen-dep16@3"
    for bad in ("trtllm-kvpool/m/s/gen-dep16", "trtllm-kvpool/m/s/gen-dep16@0", "e/m/s/x-dep16@1", "e/m/gen-dep16@1"):
        with pytest.raises(ValueError):
            ProfileRef.parse(bad)


def test_a_silicon_regime_is_data_checked_against_its_schema():
    """The regime (the exact build, kernels, KV dtype, MTP, CUDA graphs, power cap) sits beside the key, as data."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles.names import REGIME, check_regime

    ok = {"build": "image-1", "kernels": {"attn_backend": "TRTLLM"}, "kv_dtype": "fp8",
          "mtp": {"method": "DFlash", "length": 7}, "cuda_graphs": {"gen": [1, 2]}, "power_cap_w": 1400.0}
    assert check_regime(ok) == [] and check_regime(dict.fromkeys(REGIME)) == []  # (None: not recorded)
    bad = check_regime(dict(ok, kv_dtype=8, power_cap_w=True, extra=1))
    assert any("unknown field 'extra'" in b for b in bad) and any("kv_dtype is int" in b for b in bad)
    assert any("power_cap_w is bool" in b for b in bad)
    assert any("missing field 'build'" in b for b in check_regime({k: v for k, v in ok.items() if k != "build"}))
    assert check_regime(["fp8"]) and "dtype" not in REGIME  # (the key's dimensions are not regime fields)
