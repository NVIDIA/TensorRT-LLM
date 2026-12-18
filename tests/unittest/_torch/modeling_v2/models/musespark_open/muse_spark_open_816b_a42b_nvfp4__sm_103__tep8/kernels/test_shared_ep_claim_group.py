# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""shared_ep group index: MUSESPARK_OPEN_TEP8_SHARED_EP_GROUP when set, else a first-free claim in the directory."""

from unittest.mock import MagicMock

import pytest

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.kernels.shared_ep import (  # noqa: E501
    install,
)

pytestmark = pytest.mark.cpu_only


def _comm(rank, root_sends=(3, "")):
    comm = MagicMock()
    comm.Get_rank.return_value = rank
    comm.bcast.side_effect = lambda obj, root=0: obj if rank == 0 else root_sends
    return comm


def test_explicit_group_wins_and_claims_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(install.GROUP_ENV, "2")
    comm = _comm(0)
    assert install.claim_group(str(tmp_path / "rdv"), 4, comm) == 2
    comm.bcast.assert_not_called()
    assert not (tmp_path / "rdv").exists()


def test_servers_claim_distinct_indices_in_order(tmp_path, monkeypatch):
    monkeypatch.delenv(install.GROUP_ENV, raising=False)
    d = str(tmp_path)  # install() creates it on every rank
    assert [install.claim_group(d, 4, _comm(0)) for _ in range(4)] == [0, 1, 2, 3]
    comm = _comm(0)
    with pytest.raises(RuntimeError, match="all 4 group indices"):
        install.claim_group(d, 4, comm)
    comm.bcast.assert_called_once_with((-1, f"all 4 group indices in {d} are taken"), root=0)


def test_other_ranks_take_rank_zeros_index(tmp_path, monkeypatch):
    monkeypatch.delenv(install.GROUP_ENV, raising=False)
    comm = _comm(5)
    assert install.claim_group(str(tmp_path / "rdv"), 4, comm) == 3
    comm.bcast.assert_called_once_with(
        (-1, "all 4 group indices in " + str(tmp_path / "rdv") + " are taken"), root=0
    )
    assert not (tmp_path / "rdv").exists()


def test_every_rank_raises_when_rank_zero_claims_nothing(tmp_path, monkeypatch):
    """Rank 0 broadcasts the failure before raising, so the other ranks raise too instead of waiting in the bcast."""
    monkeypatch.delenv(install.GROUP_ENV, raising=False)
    with pytest.raises(RuntimeError, match="no group index claimed"):
        install.claim_group(str(tmp_path / "missing"), 4, _comm(0))
    with pytest.raises(RuntimeError, match="are taken"):
        install.claim_group(
            str(tmp_path), 4, _comm(2, root_sends=(-1, "all 4 group indices in x are taken"))
        )
