# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json

import numpy as np
import pytest

from tensorrt_llm.bench.dataset.utils import get_list_of_delays
from tensorrt_llm.bench.utils.data import create_dataset_from_stream

pytestmark = pytest.mark.cpu_only


def test_request_delay_distributions():
    with pytest.raises(ValueError, match="uniform"):
        get_list_of_delays("uniform", 0.5, 3, 42)
    assert get_list_of_delays("constant", 0.5, 3, 42) == [0.5] * 3

    state = np.random.get_state()
    try:
        delays = get_list_of_delays("exponential_dist", 0.5, 3, 42)
        assert len(delays) == 3
        assert delays == get_list_of_delays("exponential_dist", 0.5, 3, 42)
    finally:
        np.random.set_state(state)


def test_dataset_request_limit_leaves_the_next_record_unread():
    def row(task_id):
        return json.dumps({"task_id": task_id, "input_ids": [1, 2], "output_tokens": 8}) + "\n"

    stream = io.StringIO(row(0) + row(1))
    metadata, requests = create_dataset_from_stream(None, stream, num_requests=1)

    assert metadata.num_requests == 1
    assert [request.task_id for request in requests] == [0]
    assert stream.readline() == row(1)
