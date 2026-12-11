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
"""Wire format of the action routes: msgpack-numpy codec, JSON arrays, request mapping."""

import json

import msgpack
import numpy as np
import pytest
import torch

from tensorrt_llm.serve.visual_gen_action_utils import (
    UNIVERSAL_PARAMETERS,
    decode_observation_arrays,
    encode_action_body,
    pack_msgpack,
    split_action_inputs,
    to_host_arrays,
    unpack_msgpack,
    wants_msgpack_response,
)

pytestmark = pytest.mark.cpu_only


# The msgpack-numpy helpers of an SGLang / openpi-client robot client.
def _client_pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _client_unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def _client_pack(payload) -> bytes:
    return msgpack.packb(payload, default=_client_pack_array, use_bin_type=True)


def _client_unpack(body: bytes):
    return msgpack.unpackb(body, object_hook=_client_unpack_array, raw=False)


@pytest.mark.parametrize(
    "array",
    [
        np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3),
        np.linspace(-1, 1, 16, dtype=np.float32).reshape(2, 8),
        np.arange(6, dtype=np.int64).reshape(3, 2),
        np.array([True, False]),
        np.zeros((0, 8), dtype=np.float32),
    ],
    ids=["uint8-frames", "float32-rows", "int64", "bool", "empty"],
)
def test_msgpack_matches_the_client_codec(array):
    payload = {"input": {"observation": {"state": array}}, "parameters": {"seed": np.int64(3)}}
    body = _client_pack(payload)
    # The server encodes exactly as the client does, so a response decodes with it.
    assert pack_msgpack(payload) == body

    decoded = unpack_msgpack(body)
    state = decoded["input"]["observation"]["state"]
    assert state.dtype == array.dtype and state.shape == array.shape
    np.testing.assert_array_equal(state, array)
    seed = decoded["parameters"]["seed"]
    assert isinstance(seed, np.int64) and seed == 3

    round_trip = _client_unpack(pack_msgpack(decoded))
    np.testing.assert_array_equal(round_trip["input"]["observation"]["state"], array)


def test_msgpack_accepts_str_keys_and_non_contiguous_arrays():
    frames = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)[:, ::2]
    body = msgpack.packb(
        {"__ndarray__": True, "data": frames.tobytes(), "dtype": "|u1", "shape": [4, 3, 3]},
        use_bin_type=True,
    )
    np.testing.assert_array_equal(unpack_msgpack(body), frames)
    np.testing.assert_array_equal(unpack_msgpack(pack_msgpack(frames)), frames)


@pytest.mark.parametrize(
    "array_map, message",
    [
        ({b"__ndarray__": True, b"data": b"\x00" * 8, b"dtype": "|O", b"shape": [1]}, "dtype"),
        ({b"__ndarray__": True, b"data": b"\x00" * 8, b"dtype": "<c8", b"shape": [1]}, "dtype"),
        ({b"__ndarray__": True, b"data": b"\x00" * 8, b"dtype": "nope", b"shape": [1]}, "dtype"),
        ({b"__ndarray__": True, b"data": b"\x00" * 7, b"dtype": "<f4", b"shape": [2]}, "bytes"),
        ({b"__ndarray__": True, b"data": b"\x00" * 9, b"dtype": "<f4", b"shape": [2]}, "bytes"),
        ({b"__ndarray__": True, b"data": b"\x00" * 4, b"dtype": "<f4", b"shape": [-1]}, "shape"),
        ({b"__ndarray__": True, b"data": "text", b"dtype": "<f4", b"shape": [1]}, "bin"),
    ],
    ids=["object", "complex", "unknown", "short", "long", "negative-dim", "str-data"],
)
def test_msgpack_rejects_malformed_arrays(array_map, message):
    with pytest.raises(ValueError, match=message):
        unpack_msgpack(msgpack.packb({"state": array_map}, use_bin_type=True))


@pytest.mark.parametrize("body", [b"\xc1", b"\x91\x01\x02", b"\x93\x01", b'{"a": 1}'])
def test_msgpack_rejects_a_body_that_is_not_msgpack(body):
    with pytest.raises(ValueError, match="not valid msgpack"):
        unpack_msgpack(body)


def test_msgpack_refuses_object_arrays_in_a_response():
    with pytest.raises(TypeError):
        pack_msgpack({"extras": np.array([object()])})


@pytest.mark.parametrize(
    "content_type, accept, expected",
    [
        ("application/msgpack", "", True),
        ("application/x-msgpack", "", True),
        ("application/json", "application/msgpack", True),
        ("application/json", "", False),
        ("", "*/*", False),
    ],
)
def test_response_encoding_follows_content_type_or_accept(content_type, accept, expected):
    assert wants_msgpack_response(content_type, accept) is expected


def test_json_frames_and_state_become_arrays():
    frames = np.arange(2 * 3 * 2 * 3).reshape(2, 3, 2, 3) % 256
    observation = {
        "images": {"exterior": frames.tolist(), "wrist": (frames / 255.0).tolist()},
        "state": [[0.5, 1.0], [1.5, 2.0]],
        "session_id": "episode-0",
        "descriptor": [1, 2, 3],
    }
    decoded = decode_observation_arrays(observation)

    exterior, wrist = decoded["images"]["exterior"], decoded["images"]["wrist"]
    assert exterior.dtype == np.uint8 and exterior.shape == (2, 3, 2, 3)
    np.testing.assert_array_equal(exterior, frames)
    assert wrist.dtype == np.float32
    np.testing.assert_allclose(wrist, frames / 255.0, rtol=1e-6)
    np.testing.assert_array_equal(decoded["state"], [[0.5, 1.0], [1.5, 2.0]])
    # Only the frames and the state rows are arrays; every other key is untouched.
    assert decoded["session_id"] == "episode-0"
    assert decoded["descriptor"] == [1, 2, 3]
    assert observation["images"]["exterior"] == frames.tolist(), "the input is not modified"


def test_json_tensor_payload_objects_become_arrays():
    observation = {
        "images": {
            "exterior": {"values": list(range(12)), "dtype": "uint8", "shape": [1, 2, 2, 3]},
            "wrist": {"data": [[[[0.0, 0.5, 1.0]]]]},
        },
        "state": {"values": [1, 2, 3, 4], "dtype": "float32", "shape": [2, 2]},
    }
    decoded = decode_observation_arrays(observation)
    exterior = decoded["images"]["exterior"]
    assert exterior.dtype == np.uint8 and exterior.shape == (1, 2, 2, 3)
    assert decoded["images"]["wrist"].dtype == np.float32
    state = decoded["state"]
    assert state.dtype == np.float32 and state.shape == (2, 2)


def test_msgpack_arrays_pass_through_unchanged():
    frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    decoded = decode_observation_arrays({"images": {"exterior": frames}, "state": frames})
    assert decoded["images"]["exterior"] is frames
    assert decoded["state"] is frames


@pytest.mark.parametrize(
    "observation, message",
    [
        ({"images": {"exterior": [[[[256, 0, 0]]]]}}, r"images\.exterior: integer frames"),
        ({"images": {"exterior": [[[[-1, 0, 0]]]]}}, r"images\.exterior: integer frames"),
        ({"images": {"exterior": [[1, 2], [3]]}}, r"images\.exterior: not a rectangular"),
        ({"images": {"exterior": [["a", "b"]]}}, r"images\.exterior: expected numbers"),
        ({"state": [[1.0, 2.0], [3.0]]}, r"state: not a rectangular"),
        ({"state": {"values": [1, 2, 3], "shape": [2, 2]}}, r"state: 3 values"),
        ({"state": {"values": [1, 2], "dtype": "object"}}, r"unsupported array dtype"),
        ({"state": {"values": [300], "dtype": "uint8"}}, r"state: values are not an array"),
    ],
    ids=[
        "frame-above-255",
        "frame-negative",
        "ragged-frames",
        "string-frames",
        "ragged-state",
        "shape-mismatch",
        "object-dtype",
        "overflow",
    ],
)
def test_json_arrays_that_are_not_arrays_of_numbers_are_rejected(observation, message):
    with pytest.raises(ValueError, match=message):
        decode_observation_arrays(observation)


def test_values_that_are_not_arrays_reach_the_pipeline_validator():
    # A frame stack sent as a string is the validator's to reject, by its contract.
    decoded = decode_observation_arrays({"images": {"exterior": "frames.png"}, "images2": [1]})
    assert decoded == {"images": {"exterior": "frames.png"}, "images2": [1]}


def test_observation_and_parameters_split_into_fields_and_extra_params():
    frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    observation = {"images": {"exterior": frames}, "session_id": "ep", "return_video": True}
    parameters = {"seed": 7, "guidance_scale": 4.0, "guidance_scale_action": 1.5}
    fields, extra_params = split_action_inputs(observation, parameters)
    assert fields == {"seed": 7, "guidance_scale": 4.0}
    assert set(extra_params) == {"images", "session_id", "return_video", "guidance_scale_action"}
    assert extra_params["images"]["exterior"] is frames


def test_universal_fields_may_ride_in_the_observation():
    # SGLang reads seed and the guidance scales from the observation as well.
    fields, extra_params = split_action_inputs({"seed": 1, "num_inference_steps": 2}, {})
    assert fields == {"seed": 1, "num_inference_steps": 2}
    assert extra_params == {}
    assert set(UNIVERSAL_PARAMETERS) >= {"seed", "guidance_scale", "num_inference_steps"}


def test_a_key_in_both_observation_and_parameters_is_rejected():
    with pytest.raises(ValueError, match=r"\['seed'\] set both"):
        split_action_inputs({"seed": 1}, {"seed": 2})


@pytest.mark.parametrize(
    "key", ["image_reference", "video_reference", "extra_params", "num_images_per_prompt"]
)
def test_fields_an_action_request_cannot_set_are_rejected(key):
    with pytest.raises(ValueError, match=key):
        split_action_inputs({}, {key: 1})


def test_result_tensors_become_numpy():
    extras = {
        "commands": [{"pose": torch.ones(3, dtype=torch.bfloat16), "grip": 0.5}],
        "rows": (torch.arange(2),),
    }
    host = to_host_arrays(extras)
    pose = host["commands"][0]["pose"]
    assert isinstance(pose, np.ndarray) and pose.dtype == np.float32
    assert host["commands"][0]["grip"] == 0.5
    assert isinstance(host["rows"], list) and host["rows"][0].tolist() == [0, 1]


def test_body_encodings():
    body = {"data": [{"values": np.ones((2, 3), dtype=np.float32)}], "extras": {"n": np.int32(4)}}

    as_json = json.loads(encode_action_body(body, msgpack_body=False, numpy_arrays=True))
    assert as_json == {"data": [{"values": [[1.0] * 3] * 2}], "extras": {"n": 4}}

    as_numpy = _client_unpack(encode_action_body(body, msgpack_body=True, numpy_arrays=True))
    values = as_numpy["data"][0]["values"]
    assert isinstance(values, np.ndarray) and values.dtype == np.float32

    as_lists = msgpack.unpackb(encode_action_body(body, msgpack_body=True, numpy_arrays=False))
    assert as_lists == as_json
