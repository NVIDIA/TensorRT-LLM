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
"""VisualGen validation-error tests pinned on the standalone VisualGenServer."""

import pytest
from test_common.serve.app_factory import VisualGenConfig

# threadleak is off: TestClients are created in the test body and closed by the serve_env
# fixture's teardown, which runs after the leak check.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

KEEP = "today's answer must be kept (status, body and side effects)"


def test_visual_gen_server_validation_error_body(serve_env):
    server = serve_env.build_visual_gen_server(VisualGenConfig())
    client = serve_env.client(server.app, lifespan=False)

    response = client.post("/v1/images/generations", json={"prompt": 123})
    assert (response.status_code, response.json()) == (
        422,
        {
            "object": "error",
            "message": "prompt: Input should be a valid string",
            "type": "BadRequestError",
            "param": None,
            "code": 422,
        },
    ), f"VisualGen envelope: {KEEP}"

    response = client.post("/v1/images/generations", json={"prompt": "a cat", "bogus": 1})
    assert response.status_code == 422
    assert response.json()["message"] == (
        "Unknown request field 'bogus'. Pass model-specific parameters via 'extra_params' instead."
    ), f"VisualGen unknown-field message: {KEEP}"
