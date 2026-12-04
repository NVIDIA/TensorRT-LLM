# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the frozen trtllm.engine.v1 (v1.4) contract and columnar wire_codec."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONTRACT_DIR = _REPO_ROOT / "tensorrt_llm" / "contracts" / "engine" / "v1"
_PROTO_ROOT = _REPO_ROOT / "contracts"
_EXPECTED_PROTOS = (
    "capabilities",
    "common",
    "control",
    "disagg",
    "output",
    "request",
    "session",
    "stats",
)


def test_manifest_and_proto_tree_digest_match() -> None:
    manifest = json.loads((_CONTRACT_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["contract"] == "trtllm.engine.v1"
    assert manifest["protocol_version"] == {"major": 1, "minor": 4}
    assert pb.PROTOCOL_MAJOR == 1
    assert pb.PROTOCOL_MINOR == 4

    per_file: dict[str, str] = {}
    h = hashlib.sha256()
    for name in sorted(_EXPECTED_PROTOS):
        rel = f"engine/v1/{name}.proto"
        digest = hashlib.sha256((_PROTO_ROOT / rel).read_bytes()).hexdigest()
        per_file[rel] = digest
        h.update(f"{rel}\0{digest}\n".encode("utf-8"))

    computed_digest = f"sha256-tree-v1:{h.hexdigest()}"
    assert manifest["files"] == per_file
    assert manifest["tree_digest"] == computed_digest
    assert pb.TREE_DIGEST == computed_digest


def test_v1_2_request_fields() -> None:
    sampling = pb.request_pb2.SamplingParams.DESCRIPTOR.fields_by_name
    for field, number in (("use_beam_search", 23), ("watermarking", 24)):
        assert sampling[field].number == number
        assert sampling[field].has_presence
    assert sampling["decoder_output_token_prefix"].number == 25
    assert sampling["decoder_output_token_prefix"].is_repeated
    disagg = pb.request_pb2.DisaggParams.DESCRIPTOR.fields_by_name
    assert disagg["prompt_tail_omitted_tokens"].number == 5
    assert disagg["prompt_tail_omitted_tokens"].default_value == 0


def test_v1_1_additions_and_reserved_fields() -> None:
    # Request field 52 (thinking_budget) was moved to client layer and reserved.
    req_desc = pb.request_pb2.Request.DESCRIPTOR
    assert 52 not in req_desc.fields_by_number
    assert "thinking_budget" not in req_desc.fields_by_name

    # v1.1 P-2: sampled_at_unix_nanos on LoadInfo (15) and DpRankLoad (8).
    assert "sampled_at_unix_nanos" in pb.control_pb2.LoadInfo.DESCRIPTOR.fields_by_name
    assert pb.control_pb2.LoadInfo.DESCRIPTOR.fields_by_name["sampled_at_unix_nanos"].number == 15
    assert "sampled_at_unix_nanos" in pb.control_pb2.DpRankLoad.DESCRIPTOR.fields_by_name
    assert pb.control_pb2.DpRankLoad.DESCRIPTOR.fields_by_name["sampled_at_unix_nanos"].number == 8

    # v1.1 P-3: MultimodalCapabilities.image_routing_version (10);
    # io_option_keys / processor_option_keys live solely in Capabilities.ext.namespaces.
    mm_cap = pb.capabilities_pb2.MultimodalCapabilities.DESCRIPTOR.fields_by_name
    assert "image_routing_version" in mm_cap
    assert mm_cap["image_routing_version"].number == 10
    assert "io_option_keys" not in mm_cap
    assert "processor_option_keys" not in mm_cap

    # RequestTiming omits redundant queue_us (first_scheduled_us is the single queueing metric).
    rt_fields = pb.output_pb2.RequestTiming.DESCRIPTOR.fields_by_name
    assert "first_scheduled_us" in rt_fields
    assert "queue_us" not in rt_fields

    # OutputTensorKind omits unused OUTPUT_TENSOR_KIND_FIRST_GEN_LOGITS.
    otk_values = pb.output_pb2.OutputTensorKind.DESCRIPTOR.values_by_name
    assert "OUTPUT_TENSOR_KIND_FIRST_GEN_LOGITS" not in otk_values

    # KvHints / KvHintAction use extra_fields (not unknown_fields) to avoid protobuf >=4.22 C++ clash.
    for msg_cls in (pb.request_pb2.KvHints, pb.request_pb2.KvHintAction):
        fnames = msg_cls.DESCRIPTOR.fields_by_name
        assert "extra_fields" in fnames
        assert "unknown_fields" not in fnames

    # AdminCapabilities / AdminRequest / AdminResponse carry memory_report (field 7 / 9 / 3).
    assert "memory_report" in pb.capabilities_pb2.AdminCapabilities.DESCRIPTOR.fields_by_name
    assert (
        pb.capabilities_pb2.AdminCapabilities.DESCRIPTOR.fields_by_name["memory_report"].number == 7
    )
    assert "get_memory_report" in pb.control_pb2.AdminRequest.DESCRIPTOR.fields_by_name
    assert pb.control_pb2.AdminRequest.DESCRIPTOR.fields_by_name["get_memory_report"].number == 9
    assert "memory_report" in pb.control_pb2.AdminResponse.DESCRIPTOR.fields_by_name
    assert pb.control_pb2.AdminResponse.DESCRIPTOR.fields_by_name["memory_report"].number == 3
    mr_fields = pb.control_pb2.MemoryReportInfo.DESCRIPTOR.fields_by_name
    assert "reports_json" in mr_fields and "blob" in mr_fields

    # v1.1 P-4: KvEventsCapability.sources (3).
    kv_cap = pb.capabilities_pb2.KvEventsCapability.DESCRIPTOR.fields_by_name
    assert "sources" in kv_cap
    assert kv_cap["sources"].number == 3

    # Preprocessed ModelInput scalar branches (bool, i64, f64, string) and matching capability enum.
    mi_fields = pb.request_pb2.ModelInput.DESCRIPTOR.fields_by_name
    for fname, fnum in (
        ("bool_value", 5),
        ("i64_value", 6),
        ("f64_value", 7),
        ("string_value", 8),
    ):
        assert fname in mi_fields
        assert mi_fields[fname].number == fnum
    mi_enum = pb.capabilities_pb2.ModelInputValueKind.DESCRIPTOR.values_by_name
    for ename, enum_val in (
        ("MODEL_INPUT_VALUE_KIND_BOOL", 4),
        ("MODEL_INPUT_VALUE_KIND_I64", 5),
        ("MODEL_INPUT_VALUE_KIND_F64", 6),
        ("MODEL_INPUT_VALUE_KIND_STRING", 7),
    ):
        assert ename in mi_enum
        assert mi_enum[ename].number == enum_val

    # Chunked-context prefill stats on PromptInfo (9) and FinalInfo (10).
    cc_fields = pb.output_pb2.ContextChunkStats.DESCRIPTOR.fields_by_name
    assert cc_fields["computed_tokens"].number == 1
    assert cc_fields["first_begin"].number == 2
    assert cc_fields["num_chunks"].number == 3
    pi_fields = pb.output_pb2.PromptInfo.DESCRIPTOR.fields_by_name
    assert "ctx_chunks" in pi_fields and pi_fields["ctx_chunks"].number == 9
    fi_fields = pb.output_pb2.FinalInfo.DESCRIPTOR.fields_by_name
    assert "ctx_chunks" in fi_fields and fi_fields["ctx_chunks"].number == 10


def test_columnar_frame_encode_decode_roundtrip() -> None:
    extra0 = pb.output_pb2.RowExtra(
        prompt_info=pb.output_pb2.PromptInfo(
            engine_request_id=1001,
            prompt_len=16,
            max_tokens=32,
        )
    )
    rows = [
        wc.FrameRow(
            handle=101,
            seq=0,
            tokens=[10, 11],
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=wc.ROW_FLAG_FIRST_ROW | wc.ROW_FLAG_HAS_EXTRA,
            stop_index=wc.NO_STOP_INDEX,
            replace_from=wc.NO_REPLACE_FROM,
            cum_logprob=-1.25,
            decoding_iter=1,
            cached_tokens=8,
            lp_sampled=[-0.5, -0.75],
            lp_rank=[1, 2],
            lp_topk=[[(10, -0.5), (12, -1.2)], [(11, -0.75)]],
            extra=extra0,
        ),
        wc.FrameRow(
            handle=102,
            seq=1,
            tokens=[42],
            finish=pb.common_pb2.FINISH_REASON_END_ID,
            row_flags=wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
            stop_index=0,
            replace_from=0,
            cum_logprob=None,
            decoding_iter=4,
            cached_tokens=0,
            lp_sampled=[-0.1],
            lp_rank=[1],
            lp_topk=[[(42, -0.1)]],
            extra=None,
        ),
    ]

    frame = wc.encode_frame(rows, frame_seq=7, iter_first=10, iter_last=11, emit_time_ns=123456)
    raw = frame.SerializeToString()

    parsed = pb.output_pb2.Frame()
    parsed.ParseFromString(raw)
    decoded = wc.decode_frame(parsed)

    assert len(decoded) == 2
    r0, r1 = decoded
    assert r0.handle == 101
    assert r0.seq == 0
    assert r0.tokens == [10, 11]
    assert r0.finish == pb.common_pb2.FINISH_REASON_NOT_FINISHED
    assert r0.row_flags == (wc.ROW_FLAG_FIRST_ROW | wc.ROW_FLAG_HAS_EXTRA)
    assert math.isclose(r0.cum_logprob, -1.25, rel_tol=1e-6)
    assert r0.decoding_iter == 1
    assert r0.cached_tokens == 8
    assert r0.lp_rank == [1, 2]
    assert r0.lp_topk[0][0][0] == 10
    assert r0.extra is not None
    assert r0.extra.prompt_info.prompt_len == 16

    assert r1.handle == 102
    assert r1.seq == 1
    assert r1.tokens == [42]
    assert r1.finish == pb.common_pb2.FINISH_REASON_END_ID
    assert r1.stop_index == 0
    assert r1.replace_from == 0
    assert r1.cum_logprob is None
    assert r1.extra is None


def test_columnar_frame_rejects_corrupt_columns() -> None:
    frame = wc.encode_frame(
        [wc.FrameRow(handle=1, tokens=[5], finish=0, row_flags=0)],
        frame_seq=1,
        iter_first=1,
    )
    bad_handle = pb.output_pb2.Frame()
    bad_handle.CopyFrom(frame)
    bad_handle.handle = b"\x01\x02"
    with pytest.raises(ValueError, match="handle"):
        wc.decode_frame(bad_handle)


def test_signed_handoff_unsigned_and_hmac_roundtrip() -> None:
    ho = pb.disagg_pb2.KvHandoff(
        disagg_request_id=99,
        ctx_instance_id="ctx-0",
        ctx_endpoint="127.0.0.1:9000",
        transfer_backend="nixl",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[7],
    )
    unsigned = wc.sign_handoff(ho, key=None)
    assert unsigned.mac == b""
    unpacked = wc.verify_and_unpack_handoff(unsigned, require_signature=False)
    assert unpacked.disagg_request_id == 99
    assert list(unpacked.first_gen_tokens) == [7]

    key = b"secret-test-key"
    signed = wc.sign_handoff(ho, key=key, key_id="k1")
    assert len(signed.mac) == 32
    unpacked_signed = wc.verify_and_unpack_handoff(signed, keys={"k1": key}, require_signature=True)
    assert unpacked_signed.ctx_endpoint == "127.0.0.1:9000"


def _load_contract_generator() -> object:
    import importlib.util

    script = _REPO_ROOT / "scripts" / "generate_contract_protos.py"
    spec = importlib.util.spec_from_file_location("generate_contract_protos", script)
    assert spec is not None and spec.loader is not None
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


def test_generated_bindings_not_checked_in_and_manifest_check(tmp_path: Path) -> None:
    import subprocess

    gen = _load_contract_generator()

    # Verify the installed bindings have the expected proto package.
    assert pb.request_pb2.Request.DESCRIPTOR.full_name == "trtllm.engine.v1.Request"

    # When running inside a git checkout, verify _generated/ is never checked in.
    if (_REPO_ROOT / ".git").exists():
        tracked = subprocess.run(
            [
                "git",
                "-C",
                str(_REPO_ROOT),
                "ls-files",
                "tensorrt_llm/contracts/engine/v1/_generated",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert tracked.stdout.strip() == "", f"_generated/ must not be tracked: {tracked.stdout}"

    # Verify default manifest check succeeds without requiring a protoc binary.
    assert gen.main(["--check"]) == 0
    # Passing an explicit missing --out-dir must fail rather than silently returning 0.
    assert gen.main(["--check", "--out-dir", str(tmp_path / "missing")]) == 1

    # Generator refuses to overwrite a directory without its ownership marker.
    unowned = tmp_path / "unowned"
    unowned.mkdir()
    (unowned / "keep.txt").write_text("keep\n", encoding="utf-8")
    dummy_artifacts = {
        "__init__.py": b"",
        ".contracts-generated": b"Owned\n",
    }
    with pytest.raises(RuntimeError, match="missing .contracts-generated"):
        gen.write_artifacts(unowned, dummy_artifacts)
    assert (unowned / "keep.txt").read_text(encoding="utf-8") == "keep\n"

    # Replacing a symlinked output directory unlinks the symlink without modifying its target.
    target = tmp_path / "cmake_generated_py"
    target.mkdir()
    (target / "sentinel.txt").write_text("cmake-owned\n", encoding="utf-8")
    link = tmp_path / "linked_generated"
    link.symlink_to(target, target_is_directory=True)
    gen.write_artifacts(link, dummy_artifacts)
    assert not link.is_symlink() and link.is_dir()
    assert (link / ".contracts-generated").is_file()
    assert (target / "sentinel.txt").read_text(encoding="utf-8") == "cmake-owned\n"


def test_generator_roundtrip_and_import_isolation(tmp_path: Path) -> None:
    import subprocess
    import sys

    gen = _load_contract_generator()
    try:
        gen._resolve_protoc_cmd(None, include_grpc=False)
    except RuntimeError as exc:
        pytest.skip(f"No compatible protoc compiler available in test environment: {exc}")

    # Generate into an isolated package tree and actually import the generated modules
    # in a clean subprocess (separate descriptor pool from the already-imported wheel).
    pkg_root = tmp_path / "iso_pkg"
    out_dir = pkg_root / "iso_gen"
    pkg_root.mkdir()
    artifacts = gen.generate_to_dir(
        _PROTO_ROOT,
        out_dir,
        bindings_pkg="iso_gen",
    )
    expected_names = {
        "__init__.py",
        ".contracts-generated",
        *(f"{name}_pb2.py" for name in _EXPECTED_PROTOS),
        *(f"{name}_pb2.pyi" for name in _EXPECTED_PROTOS),
    }
    assert set(artifacts.keys()) == expected_names
    assert gen.main(["--check", "--out-dir", str(out_dir)]) == 0

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from iso_gen import request_pb2, output_pb2, disagg_pb2; "
                "assert request_pb2.Request.DESCRIPTOR.full_name == 'trtllm.engine.v1.Request'; "
                "assert output_pb2.Frame.DESCRIPTOR.full_name == 'trtllm.engine.v1.Frame'; "
                "assert disagg_pb2.KvHandoff.DESCRIPTOR.full_name == 'trtllm.engine.v1.KvHandoff'"
            ),
            str(pkg_root),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"Fresh import of generated bindings failed:\n{probe.stderr}"


class _FakeCudaStorage:
    def __init__(self, ref_counter_handle: bytes) -> None:
        self._ref_counter_handle = ref_counter_handle

    def _share_cuda_(
        self,
    ) -> tuple[int, bytes, int, int, bytes, int, bytes, bool]:
        return (0, b"\x11" * 64, 16, 0, self._ref_counter_handle, 0, b"", False)


class _FakeCudaTensor:
    is_cuda: bool = True
    dtype: str = "torch.float32"
    shape: tuple[int, ...] = (4,)

    def __init__(self, ref_counter_handle: bytes) -> None:
        self._storage = _FakeCudaStorage(ref_counter_handle)

    def detach(self) -> _FakeCudaTensor:
        return self

    def contiguous(self) -> _FakeCudaTensor:
        return self

    def untyped_storage(self) -> _FakeCudaStorage:
        return self._storage

    def storage_offset(self) -> int:
        return 0

    def element_size(self) -> int:
        return 4

    def numel(self) -> int:
        return 4


def test_make_cuda_ipc_ref_skips_caching_allocator_refcounter() -> None:
    # Non-empty ref_counter_handle (info[4]) cannot be carried in CudaIpcLocation;
    # make_cuda_ipc_ref must return None so callers fall back to SHM/INLINE/BLOB_FETCH.
    fake_with_refcnt = _FakeCudaTensor(ref_counter_handle=b"\x22" * 64)
    assert wc.make_cuda_ipc_ref(fake_with_refcnt) is None

    # Positive control: empty ref_counter_handle builds a TensorRef with cuda_ipc set.
    fake_without_refcnt = _FakeCudaTensor(ref_counter_handle=b"")
    res = wc.make_cuda_ipc_ref(fake_without_refcnt)
    assert res is not None
    ref, keepalive = res
    assert keepalive is fake_without_refcnt
    assert ref.WhichOneof("location") == "cuda_ipc"
    assert ref.cuda_ipc.device == 0
    assert ref.cuda_ipc.mem_handle == b"\x11" * 64
    assert ref.cuda_ipc.size == 16


def test_open_cuda_ipc_ref_raises_not_implemented(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    def _unexpected_new_shared_cuda(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("_new_shared_cuda must not be called without refcounter metadata")

    class _FakeTorchModule(types.ModuleType):
        cuda: types.SimpleNamespace
        UntypedStorage: types.SimpleNamespace

        def __init__(self) -> None:
            super().__init__("torch")
            self.cuda = types.SimpleNamespace(device_count=lambda: 1)
            self.UntypedStorage = types.SimpleNamespace(
                _new_shared_cuda=_unexpected_new_shared_cuda
            )

    monkeypatch.setitem(sys.modules, "torch", _FakeTorchModule())

    valid_ref = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[4],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0,
            mem_handle=b"\x33" * 64,
            offset=0,
            size=16,
            event_handle=b"",
        ),
        device=0,
    )
    with pytest.raises(NotImplementedError, match="refcounter"):
        wc.open_cuda_ipc_ref(valid_ref)

    # Validation still rejects malformed handles with ValueError before NotImplementedError.
    bad_ref = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[4],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0,
            mem_handle=b"short",
            offset=0,
            size=16,
            event_handle=b"",
        ),
        device=0,
    )
    with pytest.raises(ValueError, match="mem_handle"):
        wc.open_cuda_ipc_ref(bad_ref)


def test_v1_3_multimodal_fields_are_additive() -> None:
    req = pb.request_pb2
    common = pb.common_pb2
    output = pb.output_pb2
    assert req.MULTIMODAL_MODE_EMBEDDINGS == 3
    mm = req.MultimodalInput.DESCRIPTOR
    legacy = mm.fields_by_number[7]
    assert legacy.name == legacy.json_name == "embeddings"
    assert legacy.message_type is req.PrecomputedEmbedding.DESCRIPTOR
    assert not legacy.GetOptions().deprecated
    assert legacy.is_repeated
    assert req.Request.DESCRIPTOR.fields_by_name["accepts_external_tensor_results"].number == 71
    for name, number in {
        "embedding_items": 11,
        "mrope_position_ids": 12,
        "mrope_position_deltas": 13,
        "multimodal_input_layout": 14,
        "multimodal_hashes": 15,
    }.items():
        assert mm.fields_by_name[name].number == number
    assert mm.fields_by_name["embedding_items"].is_repeated
    assert (
        mm.fields_by_name["embedding_items"].message_type is req.MultimodalEmbeddingItem.DESCRIPTOR
    )
    metadata = common.ExternalTensorHandle.DESCRIPTOR.fields_by_name["metadata"]
    assert metadata.message_type is common.ModelInputProperties.DESCRIPTOR
    assert mm.fields_by_name["multimodal_hashes"].is_repeated
    kinds = pb.capabilities_pb2.ModelInputValueKind.DESCRIPTOR.values_by_name
    assert kinds["MODEL_INPUT_VALUE_KIND_SEQUENCE"].number == 8
    assert kinds["MODEL_INPUT_VALUE_KIND_EXTERNAL_TENSOR"].number == 11
    layout = mm.fields_by_name["multimodal_input_layout"]
    assert layout.type == layout.TYPE_STRING and layout.has_presence
    assert not set(req.DisaggParams.DESCRIPTOR.fields_by_number).intersection(range(10, 30))
    for name, index in {
        "cuda_ipc": 10,
        "shm_or_blob": 11,
        "nixl": 12,
        "local": 13,
    }.items():
        field = common.ExternalTensorHandle.DESCRIPTOR.fields_by_name[name]
        assert field.number == index and field.containing_oneof.name == "transport"
    for name, index in {"tensor": 10, "handle": 11}.items():
        field = req.MultimodalEmbeddingItem.DESCRIPTOR.fields_by_name[name]
        assert field.number == index and field.containing_oneof.name == "payload"
    for name in (
        "mm_embedding_handles",
        "mrope_position_ids_handle",
        "mrope_position_deltas_handle",
    ):
        field = output.RowExtra.DESCRIPTOR.fields_by_name[name]
        assert field.message_type is common.ExternalTensorHandle.DESCRIPTOR
        assert field.is_repeated == (name == "mm_embedding_handles")


def test_multimodal_contract_parses_legacy_and_current_payloads() -> None:
    from google.protobuf.json_format import Parse

    common = pb.common_pb2
    request = pb.request_pb2
    old = Parse(
        '{"mode":"MULTIMODAL_MODE_PREPROCESSED","embeddings":[{"itemIndex":3}]}',
        request.MultimodalInput(),
    )
    assert old.embeddings[0].item_index == 3
    mm = request.MultimodalInput(mode=request.MULTIMODAL_MODE_EMBEDDINGS)
    mm.embeddings.add(item_index=3, tensor=common.TensorRef(inline_bytes=b"old"))
    cuda = common.ExternalTensorHandle(
        dtype=common.DTYPE_F16,
        shape=[2, 4],
        strides=[4, 1],
        byte_size=16,
        cuda_ipc=common.CudaIpcTensorHandle(storage_handle=b"x" * 64, byte_offset=8),
    )
    nixl = common.ExternalTensorHandle(
        dtype=common.DTYPE_I64,
        shape=[1],
        strides=[1],
        byte_size=8,
        expires_at_unix_ms=2**48,
        nixl=common.NixlTensorHandle(
            agent_name="encoder",
            endpoint="encoder.example:5000",
            xfer_descriptor=b"x",
            lease_id="lease",
        ),
    )
    mm.embedding_items.add(modality="image", prompt_offset=0, token_length=2, handle=cuda)
    mm.mrope_position_ids.CopyFrom(nixl)
    mm.mrope_position_deltas.CopyFrom(nixl)
    mm.multimodal_input_layout = '{"prompt_token_ids":[0,1]}'
    mm.multimodal_hashes.append(bytes(32))
    mm.model_inputs.add(path="image.optional").null_value.SetInParent()
    assert request.MultimodalInput.FromString(mm.SerializeToString()) == mm
    extra = pb.output_pb2.RowExtra(
        mm_embedding_handles=[cuda],
        mrope_position_ids_handle=nixl,
        mrope_position_deltas_handle=nixl,
    )
    assert pb.output_pb2.RowExtra.FromString(extra.SerializeToString()) == extra
