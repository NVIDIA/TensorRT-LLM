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
"""kv_pool/directory.py: keep_on_gen's FA marks are shares of a generation rank's FA pool (keep_low_water_share,
keep_early_band_share), not bytes:
- the defaults give, on the DEP16 rank they were set on (183,744 pages of 1 MiB, 179.4375 GiB in two runs)
  exactly the pages the byte marks gave there -- 19 GiB = 19,456 pages, 7.8 GiB = 7,987.2 pages, the
  band's top 27,443.2 -- the same floats, so every comparison and every chain count made from them is the same;
- on another pool they scale with it (a DEP8 rank's 158,208 pages: 154.5 GiB);
- the admission reserve's low water is the same share of the hello's FA pool: 19 GiB to the byte there;
- the shares are checked, and the byte marks' env names refuse to start the directory."""

import math

import pytest
from directory_fakes import Pool

from tensorrt_llm._torch.pyexecutor.kv_pool import directory as kd

pytestmark = pytest.mark.cpu_only

MIB, GIB = 1 << 20, 1 << 30
DEP16_PAGES = 183744  # a DEP16 generation rank's FA pool in those runs (room total_pages, hello fa_pool_pages)


def lazy(**options) -> Pool:
    options.setdefault("keep_flow", False)  # (the marks alone: no band top from D and G)
    return Pool(gen_writeback="pull_lazy", pullers=("m0",), keep_on_gen=True, **options)


def marks(p: Pool, total: int, need: int = 0):
    return p.d._keep_marks({"total_pages": total, "need_pages": need})


def test_the_default_shares_are_the_byte_marks_on_the_dep16_rank_they_were_set_on():
    p = lazy()
    assert p.d.fa_page_bytes == MIB
    low, top = marks(p, DEP16_PAGES)
    byte_low = (
        19.0 * GIB / MIB
    )  # the byte marks' arithmetic before (keep_low_water_gib 19.0, keep_early_band_gib 7.8)
    byte_top = byte_low + 7.8 * GIB / MIB
    assert (
        (low, top) == (byte_low, byte_top) == (19456.0, 27443.2)
    )  # (the band 7,987.2 pages: not rounded, as before)
    assert marks(p, DEP16_PAGES, need=20000) == (
        20000.0,
        20000.0 + 7.8 * GIB / MIB,
    )  # (a need above it still wins)


@pytest.mark.parametrize("total", [158208, 183808, 2 * DEP16_PAGES])
def test_on_another_pool_the_marks_scale_with_it(total):
    """158,208 pages: a DEP8 rank (154.5 GiB); 183,808: the 179.5 GiB a smoke's rank had; twice the pool."""
    low, top = marks(lazy(), total)
    assert math.isclose(low, 19456 * total / DEP16_PAGES, rel_tol=1e-12)
    assert math.isclose(top - low, 7987.2 * total / DEP16_PAGES, rel_tol=1e-12)
    if total == 158208:
        assert (
            round(low, 1) == 16752.1 and round(top - low, 1) == 6877.2
        )  # (16.36 GiB and 6.72 GiB)


def test_the_options_set_the_shares_and_are_checked():
    low, top = marks(lazy(keep_low_water_share=0.25, keep_early_band_share=0.125), 1000)
    assert (low, top) == (250.0, 375.0)
    for bad in (dict(keep_low_water_share=1.0), dict(keep_early_band_share=-0.1)):
        with pytest.raises(ValueError, match="keep_low_water_share"):
            lazy(**bad)
    with pytest.raises(TypeError, match="keep_low_water_gib"):  # (the byte options are gone)
        lazy(keep_low_water_gib=19.0)


def test_the_admission_reserve_s_low_water_is_the_share_of_the_hello_s_fa_pool():
    """keep_budget_admit_reserve: B less the largest hand-off and the low water -- on the DEP16 rank 19 GiB exactly."""
    p = lazy(keep_budget=True, keep_budget_formula=2, keep_budget_admit_reserve=True)
    p.d.peers["gen0"]["fa_pool_pages"] = DEP16_PAGES
    key = next(k for k, v in p.d.gen_peers.items() if v == "gen0")
    b = p.d._kb_get(key)
    fa = DEP16_PAGES * MIB
    assert p.d.keep_low_water_share * fa == 19 * GIB
    assert p.d._kb_budget(key, b, k=0.0) == fa - (b.big + 19 * GIB)


@pytest.mark.parametrize(
    "env", ["TRTLLM_KV_POOL_GEN_LOW_WATER_GIB", "TRTLLM_KV_POOL_GEN_EARLY_BAND_GIB"]
)
def test_a_byte_mark_s_env_refuses_to_start_the_directory(env, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(env, "19.0")
    with pytest.raises(SystemExit):
        kd.main(["--address-file", str(tmp_path / "dir.addr"), "--record", "off"])
    assert env in capsys.readouterr().err and not (tmp_path / "dir.addr").exists()
