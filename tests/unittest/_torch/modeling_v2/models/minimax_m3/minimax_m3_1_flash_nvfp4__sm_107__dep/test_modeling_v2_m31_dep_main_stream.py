# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_MAINST on the MiniMax-M3.1 DEP target: the side-stream items that run on the main stream at small decode widths.
CPU only."""

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        main_stream,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("rows", [None, 0, 1, 16, 32, 33, 128])
@pytest.mark.parametrize("item", sorted(main_stream.ITEMS))
def test_only_the_workspace_build_takes_the_main_stream_up_to_32_rows(item, rows):
    want = item == "ws" and rows is not None and 0 < rows <= main_stream.MAINST_MAX_ROWS
    assert main_stream.on_main(item, rows) == want
