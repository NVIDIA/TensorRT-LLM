# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Base class of the serving classes under ``tensorrt_llm/serve/api/``."""

from http import HTTPStatus
from typing import Optional, Union

from fastapi.responses import JSONResponse, Response

from tensorrt_llm.serve._base.errors import error_body


class BaseServing:
    """Base of every serving class.

    Holds only what all serving classes share; each subclass receives its
    dependencies as explicit constructor arguments, never by reading the
    server object.
    """

    @staticmethod
    def create_error_response(
            message: str,
            err_type: str = "BadRequestError",
            status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
            error_code: Optional[Union[int, str]] = None) -> Response:
        error_response = error_body(message, err_type, status_code, error_code)
        return JSONResponse(content=error_response.model_dump(),
                            status_code=status_code.value)
