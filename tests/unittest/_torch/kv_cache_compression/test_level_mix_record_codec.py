# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GPU tests of the level-mix record codec.

The cold page it writes is read back with the real NVFP4 MLA gather ops in record layout and compared, byte for byte,
with a dequantization written here in numpy without any table or code of the codec.
"""

import ctypes
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as lm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

# GLM-5.2: 78 layers + 1 MTP layer hold the 576-wide latent; 21 full-indexer layers + the MTP layer hold an indexer
# key of 132 bytes per token; 64 tokens per block.
GLM_LAYERS = tuple(range(79))
GLM_INDEX_LAYERS = (0, 1, 2) + tuple(range(6, 75, 4)) + (78,)
GLM_TOKENS = 64
INDEX_BYTES = 132

# ---- independent reference (numpy, arithmetic; shares nothing with the codec) ------------------------------------

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def e4m3_to_float(code: np.ndarray) -> np.ndarray:
    code = code.astype(np.int64)
    exponent, mantissa = (code >> 3) & 0xF, code & 0x7
    magnitude = np.where(
        exponent == 0, mantissa / 512.0, (1.0 + mantissa / 8.0) * np.exp2(exponent - 7.0)
    )
    return np.where(code & 0x80, -magnitude, magnitude)


def float_to_e4m3(value: np.ndarray) -> np.ndarray:
    """Nearest E4M3 byte, ties to the even mantissa, saturating at 448; keeps the sign of zero."""
    value = np.asarray(value, dtype=np.float64)
    magnitude = np.abs(value)
    code = np.zeros(value.shape, dtype=np.int64)
    small = magnitude < 2.0**-6
    code[small] = np.rint(magnitude[small] * 512.0).astype(np.int64)
    mantissa, exponent = np.frexp(magnitude[~small])  # magnitude = mantissa * 2**exponent, mantissa in [0.5, 1)
    field = np.rint((mantissa * 2.0 - 1.0) * 8.0).astype(np.int64)
    code[~small] = np.minimum(((exponent.astype(np.int64) + 6) << 3) + field, 0x7E)
    return (code | (np.signbit(value).astype(np.int64) << 7)).astype(np.uint8)


def reference_dequantize(records: np.ndarray) -> np.ndarray:
    """``[..., 352]`` fp8rope records -> ``[..., 576]`` FP8 bytes, as the documented record layout says."""
    out = np.empty(records.shape[:-1] + (576,), dtype=np.uint8)
    for block in range(32):
        packed = records[..., 8 * block : 8 * block + 8]
        nibbles = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(packed.shape[:-1] + (16,))
        values = np.where(nibbles & 8, -E2M1[nibbles & 7], E2M1[nibbles & 7])
        scale = e4m3_to_float(records[..., 320 + 8 * (block % 4) + block // 4])
        out[..., 16 * block : 16 * block + 16] = float_to_e4m3(values * scale[..., None])
    out[..., 512:] = records[..., 256:320]
    return out


def reference_encode(latent: np.ndarray) -> np.ndarray:
    """``[rows, 576]`` FP8 bytes -> ``[rows, 352]`` records: scale = E4M3(max|x| / 6), value = nearest E2M1."""
    out = np.empty((latent.shape[0], 352), dtype=np.uint8)
    magnitudes = E2M1.astype(np.float32)
    parity = (np.arange(8) % 2).astype(np.int8)
    for start in range(0, latent.shape[0], 2048):
        chunk = latent[start : start + 2048]
        rows = chunk.shape[0]
        nope = e4m3_to_float(chunk[:, :512]).astype(np.float32).reshape(rows, 32, 16)
        scale_code = float_to_e4m3(np.abs(nope).max(axis=-1) / np.float32(6.0))
        scale = e4m3_to_float(scale_code).astype(np.float32)[..., None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(scale > 0, np.abs(nope / scale), np.float32(0.0))
        distance = np.abs(ratio[..., None] - magnitudes)
        nearest = distance.min(axis=-1, keepdims=True)
        # Of two equally near magnitudes take the even code.
        code = np.where(distance == nearest, parity, np.int8(9)).argmin(axis=-1)
        code = (code | ((nope < 0).astype(np.int64) << 3)).reshape(rows, 256, 2)
        record = out[start : start + 2048]
        record[:, :256] = code[:, :, 0] | (code[:, :, 1] << 4)
        record[:, 256:320] = chunk[:, 512:]
        for block in range(32):
            record[:, 320 + 8 * (block % 4) + block // 4] = scale_code[:, block]
    return out


def random_latent_rows(rows: int, rng: np.random.Generator) -> np.ndarray:
    """``[rows, 576]`` FP8 bytes: NoPE blocks spanning the whole E4M3 range, any byte in the RoPE part."""
    block_scale = np.exp2(rng.uniform(-11.0, 7.5, size=(rows, 32, 1)))
    latent = np.empty((rows, 576), dtype=np.uint8)
    latent[:, :512] = float_to_e4m3(rng.standard_normal((rows, 32, 16)) * block_scale).reshape(
        rows, 512
    )
    # Raw codes: every byte except the two NaN encodings 0x7F and 0xFF.
    raw = rng.integers(0, 254, size=(rows // 8, 512), dtype=np.uint8)
    latent[: rows // 8, :512] = raw + (raw >= 127)
    corner = rows // 8
    latent[corner, :512] = 0x00  # zeros
    latent[corner + 1, :512] = 0x80  # negative zeros
    latent[corner + 2, :512] = 0x7E  # 448, the largest value
    latent[corner + 3, :512] = 0xFE  # -448
    latent[corner + 4, :512] = 0x01  # the smallest subnormal: the block scale rounds to 0
    latent[corner + 5, :512] = 0x00
    latent[corner + 5, 0:512:16] = 0xFE  # one large value per block
    latent[:, 512:] = rng.integers(0, 256, size=(rows, 64), dtype=np.uint8)
    return latent


# ---- helpers ----------------------------------------------------------------------------------------------------


def make_pools(slots, layers, index_layers, tokens, seed, index_slot_padding=0):
    rng = np.random.default_rng(seed)
    key = random_latent_rows(slots * len(layers) * tokens, rng).reshape(slots, -1)
    index = rng.integers(
        0,
        256,
        size=(slots, len(index_layers) * tokens * INDEX_BYTES + index_slot_padding),
        dtype=np.uint8,
    )
    return torch.from_numpy(key).cuda(), torch.from_numpy(index).cuda()


def make_lifecycle(key_pool, index_pool, layers, index_layers, tokens, key_order=None):
    """A stand-in for the native ResolvedHotLifecycle; ``key_order[i]`` is the layer stored i-th in the key slot."""
    key_bytes, index_bytes = tokens * 576, tokens * INDEX_BYTES
    key_order = list(layers) if key_order is None else list(key_order)

    def hot(pool, offset, nbytes):
        return SimpleNamespace(
            raw_base=pool.data_ptr() + offset, raw_slot_bytes=pool.shape[1], raw_bytes=nbytes
        )

    out = {}
    for layer in layers:
        out[layer] = {"key": hot(key_pool, key_order.index(layer) * key_bytes, key_bytes)}
        if layer in index_layers:
            out[layer]["index_key"] = hot(
                index_pool, index_layers.index(layer) * index_bytes, index_bytes
            )
    return SimpleNamespace(life_cycle_id=0, layers=out)


def pairs(dst, src):
    return np.ascontiguousarray(np.stack([dst, src], axis=1).astype(np.int32))


def run_codec(provider, state, cold_base, dst, src, stream, encode):
    index = pairs(dst, src)
    call = provider.encode_cold_pages if encode else provider.decode_cold_pages
    call(state, 0, cold_base, index.ctypes.data, len(dst), stream.cuda_stream)
    stream.synchronize()


def gather_rows(cold_base, rows: np.ndarray, num_pool_rows: int) -> np.ndarray:
    """Read record rows with the decode gather op; returns ``[len(rows), 576]`` FP8 bytes."""
    pointers = torch.tensor([[[cold_base, 0], [0, 0]]], dtype=torch.int64)
    mapping = torch.zeros((1, 2), dtype=torch.int32)
    global_indices = torch.from_numpy(rows.astype(np.int32)).cuda().view(-1, 64)
    out = torch.zeros((global_indices.shape[0], 64, 576), dtype=torch.uint8, device="cuda")
    out = out.view(torch.float8_e4m3fn)
    compact = torch.full_like(global_indices, -7)
    torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
        pointers,
        mapping,
        global_indices,
        out,
        compact,
        torch.ones(1, dtype=torch.float32, device="cuda"),
        0,
        lm.RECORD_RESIDUAL_DIM,
        num_pool_rows,
    )
    torch.cuda.synchronize()
    expected_compact = torch.arange(global_indices.numel(), dtype=torch.int32, device="cuda")
    assert torch.equal(compact.view(-1), expected_compact), "the gather dropped a row"
    return out.view(torch.uint8).view(-1, 576).cpu().numpy()


def all_rows(layout, cold_pages, layers, tokens) -> np.ndarray:
    """Row index of every (page, layer, token), in that order."""
    return np.array(
        [
            layout.row_index(page, layer, token)
            for page in cold_pages
            for layer in layers
            for token in range(tokens)
        ],
        dtype=np.int64,
    )


def check_error_bound(original: np.ndarray, restored: np.ndarray) -> float:
    """Each block's error stays within what its scale allows; returns the signal-to-noise ratio in dB."""
    x = e4m3_to_float(original[..., :512]).reshape(-1, 32, 16)
    y = e4m3_to_float(restored[..., :512]).reshape(-1, 32, 16)
    scale = e4m3_to_float(float_to_e4m3(np.abs(x).max(axis=-1) / 6.0))[..., None]
    # 1.5 scales: half the widest E2M1 gap (4 to 6), or the clip of the largest value, plus the E4M3 rounding of
    # the result. 3 * 2^-9: a subnormal scale is off by up to half a step, which clips the largest value by that
    # much; a block whose scale rounds to 0 reads back as zeros and holds nothing larger.
    bound = 1.5 * scale + 3.0 * 2.0**-9
    assert np.all(np.abs(x - y) <= bound), "a value is further from the original than its block scale allows"
    return float(10 * np.log10((x**2).sum() / ((x - y) ** 2).sum()))


def glm_setup(slots, seed=0):
    key_pool, index_pool = make_pools(slots, GLM_LAYERS, GLM_INDEX_LAYERS, GLM_TOKENS, seed)
    provider = lm.LevelMixRecordCodecProvider()
    state = lm._CodecState(layer_ids=GLM_LAYERS, tokens_per_block=GLM_TOKENS)
    lifecycle = make_lifecycle(key_pool, index_pool, GLM_LAYERS, GLM_INDEX_LAYERS, GLM_TOKENS)
    provider.configure(state, [lifecycle])
    return provider, state, key_pool, index_pool


# ---- tests ------------------------------------------------------------------------------------------------------


def test_reference_is_self_consistent() -> None:
    """The numpy reference decodes every E4M3 byte and encodes it back (guards the reference itself)."""
    codes = np.array([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=np.uint8)
    assert np.array_equal(float_to_e4m3(e4m3_to_float(codes)), codes)
    assert e4m3_to_float(np.array([0x7E]))[0] == 448.0 and e4m3_to_float(np.array([0x01]))[0] == 2.0**-9
    # Ties go to the even mantissa: 2^-10 is halfway between 0 and the smallest subnormal, 1.0625 between 1 and 1.125.
    assert list(float_to_e4m3(np.array([2.0**-10, 3 * 2.0**-10, 1.0625, 1.1875, 1000.0]))) == [
        0x00,
        0x02,
        0x38,
        0x3A,
        0x7E,
    ]


def test_glm52_page_layout() -> None:
    provider, state, key_pool, index_pool = glm_setup(slots=1)
    layout = state.layouts[0]
    assert len(GLM_INDEX_LAYERS) == 22
    assert layout.key_layer_ids == GLM_LAYERS
    assert layout.used_bytes == 79 * 64 * 352 + 22 * 64 * 132 == 1_965_568
    assert layout.cold_page_bytes == 1_965_568 and layout.cold_page_bytes % 352 == 0
    assert layout.cold_page_bytes % 16 == 0 and layout.rows_per_page == 5584
    # One run of 79 contiguous key buffers, one run of 22 contiguous indexer buffers.
    assert [(r.hot_bytes, r.cold_offset, r.cold_bytes) for r in layout.key_regions] == [
        (79 * 64 * 576, 0, 79 * 64 * 352)
    ]
    assert [(r.hot_bytes, r.cold_offset, r.cold_bytes) for r in layout.other_regions] == [
        (22 * 64 * 132, 1_779_712, 185_856)
    ]
    assert layout.other_buffers[0] == (0, "index_key", 1_779_712, 8448)
    assert layout.other_buffers[-1] == (78, "index_key", 1_779_712 + 21 * 8448, 8448)
    assert layout.row_index(3, 41, 5) == 3 * 5584 + 41 * 64 + 5


def test_glm52_encode_gather_decode() -> None:
    slots, cold_pages = 6, 8
    provider, state, key_pool, index_pool = glm_setup(slots)
    layout = state.layouts[0]
    original_key = key_pool.cpu().numpy().reshape(slots, 79, 64, 576)
    original_index = index_pool.cpu().numpy()
    cold = torch.full((cold_pages, layout.cold_page_bytes), 0xA5, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()

    hot_src, cold_dst = [0, 3, 4, 1], [5, 0, 7, 2]
    run_codec(provider, state, cold.data_ptr(), cold_dst, hot_src, stream, encode=True)
    blob = cold.cpu().numpy()
    # Timing of a second, identical call (tables and views exist by now); informative only.
    started = time.perf_counter()
    run_codec(provider, state, cold.data_ptr(), cold_dst, hot_src, stream, encode=True)
    encode_ms = (time.perf_counter() - started) * 1e3 / len(cold_dst)
    assert np.array_equal(cold.cpu().numpy(), blob)
    assert np.all(blob[[1, 3, 4, 6]] == 0xA5), "encode wrote a cold page it was not given"
    assert np.array_equal(key_pool.cpu().numpy().reshape(original_key.shape), original_key)

    # The records are the ones an independent encoder writes for the same pages.
    records = blob[cold_dst, : 79 * 64 * 352].reshape(4, 79, 64, 352)
    expected_records = reference_encode(original_key[hot_src].reshape(-1, 576)).reshape(
        records.shape
    )
    assert np.array_equal(records, expected_records)
    # (c) cold side: the indexer keys follow the records, unchanged.
    assert np.array_equal(blob[cold_dst, 79 * 64 * 352 :], original_index[hot_src])

    # (a) the decode gather reads every record of the four pages where they lie.
    expected = reference_dequantize(records)
    rows = all_rows(layout, cold_dst, GLM_LAYERS, GLM_TOKENS)
    assert rows.max() < cold_pages * layout.rows_per_page
    gathered = gather_rows(cold.data_ptr(), rows, cold_pages * layout.rows_per_page)
    gathered = gathered.reshape(expected.shape)
    assert np.array_equal(gathered[..., 512:], original_key[hot_src][..., 512:]), "RoPE not exact"
    assert np.array_equal(gathered, expected)
    snr = check_error_bound(original_key[hot_src], gathered)
    print(f"GLM-5.2 geometry: 4 pages, {rows.size} rows gathered; NoPE SNR vs FP8 original {snr:.1f} dB")

    # (b) decode into two other hot slots; the slots that were not named keep their bytes.
    hot_dst, cold_src = [5, 2], [7, 0]
    run_codec(provider, state, cold.data_ptr(), hot_dst, cold_src, stream, encode=False)
    started = time.perf_counter()  # a second, identical call, as for the encode timing
    run_codec(provider, state, cold.data_ptr(), hot_dst, cold_src, stream, encode=False)
    decode_ms = (time.perf_counter() - started) * 1e3 / len(hot_dst)
    print(f"codec time per GLM-5.2 page: encode {encode_ms:.1f} ms, decode {decode_ms:.1f} ms")
    restored_key = key_pool.cpu().numpy().reshape(original_key.shape)
    restored_index = index_pool.cpu().numpy()
    source_of = {7: 4, 0: 3}  # cold page -> the hot slot it was encoded from
    for dst, cold_page in zip(hot_dst, cold_src):
        src = source_of[cold_page]
        assert np.array_equal(restored_key[dst], expected[cold_dst.index(cold_page)])
        assert np.array_equal(restored_key[dst][..., 512:], original_key[src][..., 512:])
        assert np.array_equal(restored_index[dst], original_index[src])  # (c) hot side
    for untouched in (0, 1, 3, 4):
        assert np.array_equal(restored_key[untouched], original_key[untouched])
        assert np.array_equal(restored_index[untouched], original_index[untouched])
    assert np.array_equal(cold.cpu().numpy(), blob), "decode changed the cold pages"

    # A decoded page encoded again (level 1 -> level 0 -> level 1) is quantized a second time. Its RoPE and indexer
    # bytes are the same; how many NoPE records come out identical is reported, not required.
    run_codec(provider, state, cold.data_ptr(), [1], [5], stream, encode=True)
    again = cold[1].cpu().numpy()
    assert np.array_equal(again[79 * 64 * 352 :], blob[7][79 * 64 * 352 :])
    first_pass = blob[7][: 79 * 64 * 352].reshape(-1, 352)
    second_pass = again[: 79 * 64 * 352].reshape(-1, 352)
    assert np.array_equal(second_pass[:, 256:320], first_pass[:, 256:320])
    same = float(np.mean(np.all(second_pass == first_pass, axis=1)))
    twice = reference_dequantize(second_pass)
    changed = float(np.mean(twice[:, :512] != expected[cold_dst.index(7)].reshape(-1, 576)[:, :512]))
    print(
        f"encode(decode(page)): {same:.1%} of {first_pass.shape[0]} records identical; "
        f"{changed:.2%} of NoPE values read back differently after the second pass"
    )


@pytest.mark.parametrize("layer", [0, 41, 78])
def test_glm52_context_gather(layer: int) -> None:
    """The prefill gather takes the page table itself, with the page stride in rows."""
    slots, cold_pages = 5, 6
    provider, state, key_pool, index_pool = glm_setup(slots, seed=1)
    layout = state.layouts[0]
    cold = torch.zeros((cold_pages, layout.cold_page_bytes), dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    hot_src, cold_dst = [0, 1, 2, 3, 4], [4, 0, 5, 2, 1]
    run_codec(provider, state, cold.data_ptr(), cold_dst, hot_src, stream, encode=True)
    records = cold.cpu().numpy()[:, : 79 * 64 * 352].reshape(cold_pages, 79, 64, 352)
    expected = reference_dequantize(records[:, layer])  # [cold page, token, 576]

    # Request 0 holds blocks at cold pages 4, 0, 5 (170 tokens); request 1 at 2, 1 (128 tokens).
    block_table = torch.tensor([[4, 0, 5], [2, 1, -1]], dtype=torch.int32, device="cuda")
    lengths = [170, 128]
    cu_kv_lengths = torch.tensor([0, 170, 298], dtype=torch.int64, device="cuda")
    rng = np.random.default_rng(7)
    topk = 48
    query_requests = np.array([0, 0, 1, 1, 0], dtype=np.int32)
    local = np.stack(
        [rng.choice(lengths[request], size=topk, replace=False) for request in query_requests]
    ).astype(np.int32)
    local_topk = torch.from_numpy(local).cuda()
    out = torch.zeros((298, 1, 576), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    compact = torch.full_like(local_topk, -7)
    torch.ops.trtllm.nvfp4_mla_context_kv_cache_gather(
        torch.tensor([[[cold.data_ptr(), 0], [0, 0]]], dtype=torch.int64),
        torch.zeros((1, 2), dtype=torch.int32),
        local_topk,
        torch.from_numpy(query_requests).cuda(),
        block_table,
        cu_kv_lengths,
        out,
        compact,
        torch.ones(1, dtype=torch.float32, device="cuda"),
        0,
        298,
        GLM_TOKENS,
        layout.rows_per_page,  # page stride, in rows
        layout.key_layer_ids.index(layer),  # layer position inside the page
        lm.RECORD_RESIDUAL_DIM,
        cold_pages * layout.rows_per_page,
    )
    torch.cuda.synchronize()
    compact = compact.cpu().numpy()
    out = out.view(torch.uint8).view(298, 576).cpu().numpy()
    assert compact.min() >= 0, "the context gather dropped a selected token"
    table = block_table.cpu().numpy()
    for query, request in enumerate(query_requests):
        for column in range(topk):
            token = int(local[query, column])
            page = table[request, token // GLM_TOKENS]
            assert np.array_equal(out[compact[query, column]], expected[page, token % GLM_TOKENS])


def test_padding_split_runs_and_slot_padding() -> None:
    """A page that needs padding, key buffers stored out of layer order (three runs), a padded indexer slot."""
    layers, index_layers, tokens, slots, cold_pages = (0, 1, 2), (1,), 4, 5, 4
    key_pool, index_pool = make_pools(slots, layers, index_layers, tokens, 3, index_slot_padding=72)
    provider = lm.LevelMixRecordCodecProvider()
    state = lm._CodecState(layer_ids=layers, tokens_per_block=tokens)
    lifecycle = make_lifecycle(key_pool, index_pool, layers, index_layers, tokens, key_order=(2, 1, 0))
    provider.configure(state, [lifecycle])
    layout = state.layouts[0]
    assert len(layout.key_regions) == 3 and layout.used_bytes == 3 * 4 * 352 + 528 == 4752
    assert layout.cold_page_bytes == 4928 and layout.rows_per_page == 14

    original_key = key_pool.cpu().numpy().reshape(slots, 3, tokens, 576)[:, ::-1]  # [slot, layer, token]
    original_index = index_pool.cpu().numpy()
    cold = torch.full((cold_pages, 4928), 0xA5, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    hot_src, cold_dst = [4, 0], [1, 3]
    run_codec(provider, state, cold.data_ptr(), cold_dst, hot_src, stream, encode=True)
    blob = cold.cpu().numpy()
    records = blob[cold_dst, :4224].reshape(2, 3, tokens, 352)
    assert np.array_equal(
        records, reference_encode(original_key[hot_src].reshape(-1, 576)).reshape(records.shape)
    )
    assert np.array_equal(blob[cold_dst, 4224:4752], original_index[hot_src, :528])
    assert np.all(blob[cold_dst, 4752:] == 0) and np.all(blob[[0, 2]] == 0xA5)

    # Gather 64 rows per page: the 12 real ones and, to fill the op's row, repeats of the first.
    expected = reference_dequantize(records)
    rows = all_rows(layout, cold_dst, layers, tokens).reshape(2, 12)
    padded = np.concatenate([rows, np.repeat(rows[:, :1], 52, axis=1)], axis=1).reshape(-1)
    gathered = gather_rows(cold.data_ptr(), padded, cold_pages * 14).reshape(2, 64, 576)[:, :12]
    assert np.array_equal(gathered.reshape(expected.shape), expected)

    run_codec(provider, state, cold.data_ptr(), [2, 1], [3, 1], stream, encode=False)
    restored_key = key_pool.cpu().numpy().reshape(slots, 3, tokens, 576)[:, ::-1]
    restored_index = index_pool.cpu().numpy()
    assert np.array_equal(restored_key[2], expected[1]) and np.array_equal(restored_key[1], expected[0])
    assert np.array_equal(restored_index[2, :528], original_index[0, :528])
    assert np.array_equal(restored_index[1, :528], original_index[4, :528])
    # The bytes of the indexer slot past the buffer are not the codec's to write.
    assert np.array_equal(restored_index[:, 528:], original_index[:, 528:])
    for untouched in (0, 3, 4):
        assert np.array_equal(restored_key[untouched], original_key[untouched])


@pytest.mark.parametrize("mutation", ["none", "scale_order", "nibble_order", "rope_position"])
def test_gather_detects_a_wrong_record(mutation: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative control: with a deliberately wrong record the gather comparison of the tests above fails."""
    layers, tokens = (0, 1), 32
    key_pool, index_pool = make_pools(2, layers, (), tokens, 9)
    encode = lm.encode_records

    def wrong(latent, tables):
        record = encode(latent, tables)
        if mutation == "scale_order":  # block scales in natural order instead of 8 * (b % 4) + b // 4
            record[:, 320:] = record[:, 320:][:, tables.scale_position]
        elif mutation == "nibble_order":  # the two values of a byte swapped
            record[:, :256] = (record[:, :256] << 4) | (record[:, :256] >> 4)
        elif mutation == "rope_position":  # RoPE bytes behind the scales
            record[:, 256:] = torch.cat((record[:, 320:], record[:, 256:320]), dim=1)
        return record

    monkeypatch.setattr(lm, "encode_records", wrong)
    provider = lm.LevelMixRecordCodecProvider()
    state = lm._CodecState(layer_ids=layers, tokens_per_block=tokens)
    provider.configure(state, [make_lifecycle(key_pool, index_pool, layers, (), tokens)])
    layout = state.layouts[0]
    cold = torch.zeros((2, layout.cold_page_bytes), dtype=torch.uint8, device="cuda")
    run_codec(provider, state, cold.data_ptr(), [1], [0], torch.cuda.Stream(), encode=True)
    original = key_pool[0].cpu().numpy().reshape(2 * tokens, 576)
    expected = reference_dequantize(reference_encode(original))
    gathered = gather_rows(cold.data_ptr(), all_rows(layout, [1], layers, tokens), 2 * layout.rows_per_page)
    assert np.array_equal(gathered, expected) == (mutation == "none")


def test_page_beyond_4_gib() -> None:
    """A cold page whose byte offset from the pool base does not fit 32 bits is written and gathered correctly."""
    cold_pages = 2200  # 2200 * 1,965,568 B = 4.03 GiB
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 7 << 30:
        pytest.skip("needs 7 GiB of free GPU memory")
    provider, state, key_pool, index_pool = glm_setup(slots=2, seed=5)
    layout = state.layouts[0]
    assert (cold_pages - 1) * layout.cold_page_bytes > 1 << 32
    cold = torch.zeros((cold_pages, layout.cold_page_bytes), dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    original_key = key_pool.cpu().numpy().reshape(2, 79, 64, 576)
    run_codec(provider, state, cold.data_ptr(), [cold_pages - 1, 3], [1, 0], stream, encode=True)
    records = cold[cold_pages - 1, : 79 * 64 * 352].cpu().numpy().reshape(79, 64, 352)
    assert np.array_equal(records, reference_encode(original_key[1].reshape(-1, 576)).reshape(79, 64, 352))
    assert int(cold[4 : cold_pages - 1].max()) == 0 and int(cold[:3].max()) == 0
    expected = reference_dequantize(records)
    rows = all_rows(layout, [cold_pages - 1], GLM_LAYERS, GLM_TOKENS)
    assert rows.max() < 2**31
    gathered = gather_rows(cold.data_ptr(), rows, cold_pages * layout.rows_per_page)
    assert np.array_equal(gathered.reshape(expected.shape), expected)
    run_codec(provider, state, cold.data_ptr(), [0], [cold_pages - 1], stream, encode=False)
    assert np.array_equal(key_pool[0].cpu().numpy().reshape(79, 64, 576), expected)


def test_codec_ownership_rules() -> None:
    """Which life cycles the provider takes; everything else keeps the lossless default (None or not owned)."""
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig, BufferConfig

    tokens = 8
    latent = lambda: BufferConfig(role="key", size=tokens * 576)  # noqa: E731
    index = lambda: BufferConfig(role="index_key", size=tokens * INDEX_BYTES)  # noqa: E731

    def config(layers):
        return SimpleNamespace(tokens_per_block=tokens, layers=layers)

    def owned(layers, dtype=DataType.FP8, **kwargs):
        provider = lm.LevelMixRecordCodecProvider()
        codec = provider.create_cold_page_codec(config(layers), runtime_dtype=dtype, **kwargs)
        return codec, (provider.states[-1].layer_ids if provider.states else None)

    glm_like = [
        AttentionLayerConfig(layer_id=0, buffers=[latent(), index()]),
        AttentionLayerConfig(layer_id=1, buffers=[latent()]),
    ]
    codec, layer_ids = owned(glm_like)
    assert codec is not None and layer_ids == (0, 1)
    assert owned(glm_like, dtype=DataType.BF16) == (None, None)
    assert owned(glm_like, dtype=DataType.NVFP4) == (None, None)
    assert owned(glm_like, is_draft=True) == (None, None)
    # A dense K/V layer in the same life cycle: the life cycle is not taken.
    dense = AttentionLayerConfig(
        layer_id=2,
        buffers=[BufferConfig(role="key", size=4096), BufferConfig(role="value", size=4096)],
    )
    assert owned(glm_like + [dense]) == (None, None)
    # The same layer in a life cycle of its own (a sliding window): only the latent life cycle is taken.
    windowed = AttentionLayerConfig(
        layer_id=2,
        buffers=[BufferConfig(role="key", size=4096), BufferConfig(role="value", size=4096)],
        sliding_window_size=16,
        num_sink_tokens=0,
    )
    codec, layer_ids = owned(glm_like + [windowed])
    assert codec is not None and layer_ids == (0, 1)


def test_switch_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(lm.LEVEL_MIX_ENV, raising=False)
    assert not lm.level_mix_enabled() and lm.create_provider_from_env() is None
    for off in ("", "0", "off"):
        monkeypatch.setenv(lm.LEVEL_MIX_ENV, off)
        assert lm.create_provider_from_env() is None
    monkeypatch.setenv(lm.LEVEL_MIX_ENV, "first_last_n:128:128")
    assert isinstance(lm.create_provider_from_env(), lm.LevelMixRecordCodecProvider)


def test_builder_hook_follows_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The one hook in the executor's builder: nothing changes unless TRTLLM_KV_LEVEL_MIX is set. With it,
    the provider is the one the model's cache manager class names for its low-precision format: this codec for
    the DSA family (GLM-5.2) with an FP8 KV cache."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.pyexecutor import _util as util_mod
    from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch, level_mix_wiring
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts
    from tensorrt_llm.bindings import DataType

    creator = object.__new__(util_mod.KvCacheCreator)
    creator._llm_args = SimpleNamespace(kv_cache_compression_config=None)
    creator._model_engine = None
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    monkeypatch.delenv(lm.LEVEL_MIX_ENV, raising=False)
    assert creator._create_kv_cache_compression_manager(None) is None
    assert creator._cold_page_codec_provider_built is False  # the level-mix branch was not entered
    monkeypatch.setenv(lm.LEVEL_MIX_ENV, "first_last_n:128:128")
    # What KvCacheCreator.__init__ leaves once it knows the manager class: the mode that class runs.
    creator._kv_cache_manager_cls = DSACacheManagerV2
    creator._level_mix_effective = level_mix_wiring.export_effective_level_mix(
        None, DSACacheManagerV2, LevelMixFacts(kv_dtype=DataType.FP8, attn_backend="TRTLLM")
    )
    level_mix_switch.set_deployment_facts(None)
    assert creator._level_mix_effective.low_format == "fp8rope"
    provider = creator._create_kv_cache_compression_manager(None)
    assert isinstance(provider, lm.LevelMixRecordCodecProvider)
    assert provider.provides_cold_page_codec and not provider.uses_iteration_lifecycle
    assert creator._create_kv_cache_compression_manager(None) is provider  # built once


def test_real_manager_second_gpu_level() -> None:
    """KV cache manager V2 itself drives the codec: pages of a suspended request are pushed to a second GPU level,
    read there with the gather, and brought back."""
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        DEFAULT_BEAM_INDEX,
        GPU_LEVEL,
        AttentionLayerConfig,
        BatchDesc,
        BufferConfig,
        CacheLevel,
        GpuCacheTierConfig,
        KVCacheDesc,
        KVCacheManager,
        KVCacheManagerConfig,
        PageIndexMode,
        ReuseScope,
    )

    torch.zeros(1, device="cuda")  # the manager uses the CUDA context torch created
    tokens, layers, index_layers, blocks = 64, (0, 1, 2, 3, 4, 5), (0, 2, 5), 3
    key_bytes, index_bytes = tokens * 576, tokens * INDEX_BYTES
    cfg = KVCacheManagerConfig(
        tokens_per_block=tokens,
        cache_tiers=[GpuCacheTierConfig(quota=8 << 20), GpuCacheTierConfig(quota=16 << 20)],
        layers=[
            AttentionLayerConfig(
                layer_id=layer,
                buffers=[BufferConfig(role="key", size=key_bytes)]
                + ([BufferConfig(role="index_key", size=index_bytes)] if layer in index_layers else []),
            )
            for layer in layers
        ],
        constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=blocks * tokens, history_length=0)])],
        max_util_for_resume=1.0,
    )
    provider = lm.LevelMixRecordCodecProvider()
    calls = {"encode": [], "decode": []}

    def spy(name, original):
        def wrapped(state, lifecycle_index, cold_base, page_indices, num_pages, stream):
            index = np.empty((num_pages, 2), dtype=np.int32)
            ctypes.memmove(index.ctypes.data, page_indices, 8 * num_pages)
            calls[name].append((cold_base, index, stream))
            return original(state, lifecycle_index, cold_base, page_indices, num_pages, stream)

        return wrapped

    provider.encode_cold_pages = spy("encode", provider.encode_cold_pages)
    provider.decode_cold_pages = spy("decode", provider.decode_cold_pages)
    codec = provider.create_cold_page_codec(
        cfg,
        runtime_dtype=DataType.FP8,
        pp_layers=layers,
        num_kv_heads_per_layer=[1] * len(layers),
        head_dim_per_layer=[576] * len(layers),
    )
    assert codec is not None
    manager = KVCacheManager(cfg, cold_page_codec=codec)
    kv_caches = []
    try:
        layout = provider.states[-1].layouts[0]
        assert layout.key_layer_ids == layers
        assert layout.cold_page_bytes == 6 * 64 * 352 + 3 * index_bytes == 160_512
        life_cycle = manager.get_layer_group_id(0)
        cold_group = manager.get_life_cycle_pool_group_indices(CacheLevel(1))[life_cycle]
        cold_stats = manager.get_storage_statistics(CacheLevel(1))[cold_group]
        assert list(cold_stats.slot_sizes) == [layout.cold_page_bytes]
        hot_group = manager.get_life_cycle_pool_group_indices(GPU_LEVEL)[life_cycle]
        hot_slots = manager.get_storage_statistics(GPU_LEVEL)[hot_group].total
        assert hot_slots >= blocks and cold_stats.total >= blocks

        def buffer_views(kv_cache):
            """``{(layer, role): [one uint8 view per block]}`` of the request's hot pages."""
            mode = (
                PageIndexMode.SHARED
                if kv_cache.supports_index_mode(PageIndexMode.SHARED, life_cycle)
                else PageIndexMode.PER_LAYER
            )
            base_pages = list(kv_cache.get_base_page_indices(life_cycle, DEFAULT_BEAM_INDEX))
            views = {}
            for layer in layers:
                for role, nbytes in (("key", key_bytes), ("index_key", index_bytes)):
                    if role == "index_key" and layer not in index_layers:
                        continue
                    pool = manager.get_mem_pool_base_address(layer, role, mode)
                    stride = manager.get_page_stride(layer, role)
                    pages = manager.get_page_index_converter(layer, role)(
                        base_pages,
                        mode,
                        kv_cache.get_swa_scratch_range(life_cycle) or None,
                        kv_cache.get_scratch_slots(life_cycle),
                    )
                    views[(layer, role)] = [
                        lm.convert_to_torch_tensor(
                            lm.TensorWrapper(int(pool) + stride * int(page), torch.uint8, [nbytes])
                        )
                        for page in list(pages)[:blocks]
                    ]
            return views, [int(page) for page in base_pages[:blocks]]

        rng = np.random.default_rng(11)
        data = {
            (layer, "key"): random_latent_rows(blocks * tokens, rng).reshape(blocks, tokens, 576)
            for layer in layers
        }
        data.update(
            {
                (layer, "index_key"): rng.integers(0, 256, size=(blocks, index_bytes), dtype=np.uint8)
                for layer in index_layers
            }
        )

        # Request 1: three full blocks, written and committed, then suspended.
        stream = torch.cuda.Stream()
        prompt = list(range(blocks * tokens))
        first = manager.create_kv_cache(ReuseScope(lora_id=None), prompt)
        kv_caches.append(first)
        assert first.resume(stream.cuda_stream) and first.resize(blocks * tokens)
        views, hot_pages = buffer_views(first)
        with torch.cuda.stream(stream):
            for key, blocks_of in views.items():
                for block, view in enumerate(blocks_of):
                    view.copy_(torch.from_numpy(data[key][block].reshape(-1)).cuda())
        first.commit(prompt)
        stream.synchronize()
        first.suspend()

        # Request 2 takes every hot slot, so request 1's pages have to move to the second GPU level.
        other_stream = torch.cuda.Stream()
        other_prompt = list(range(100_000, 100_000 + hot_slots * tokens))
        second = manager.create_kv_cache(ReuseScope(lora_id=None), other_prompt)
        kv_caches.append(second)
        assert second.resume(other_stream.cuda_stream) and second.resize(hot_slots * tokens)
        other_stream.synchronize()
        stream.synchronize()
        for _, _, used_stream in calls["encode"]:
            torch.cuda.ExternalStream(used_stream).synchronize()
        encoded = np.concatenate([index for _, index, _ in calls["encode"]])
        assert sorted(encoded[:, 1].tolist()) == sorted(hot_pages), (encoded, hot_pages)
        assert len({base for base, _, _ in calls["encode"]}) == 1
        cold_base = calls["encode"][0][0]
        assert cold_base % 16 == 0
        cold_page_of_block = {
            hot_pages.index(int(hot)): int(cold_page) for cold_page, hot in encoded
        }

        # (a) read every record where the manager put it, (c) the indexer keys behind the records.
        num_pool_rows = cold_stats.total * layout.rows_per_page
        cold_pages = [cold_page_of_block[block] for block in range(blocks)]
        gathered = gather_rows(
            cold_base, all_rows(layout, cold_pages, layers, tokens), num_pool_rows
        ).reshape(blocks, len(layers), tokens, 576)
        original = np.stack([data[(layer, "key")] for layer in layers], axis=1)
        expected = reference_dequantize(
            reference_encode(original.reshape(-1, 576)).reshape(blocks, len(layers), tokens, 352)
        )
        assert np.array_equal(gathered[..., 512:], original[..., 512:]), "RoPE not exact"
        assert np.array_equal(gathered, expected)
        level_one = lm.convert_to_torch_tensor(
            lm.TensorWrapper(cold_base, torch.uint8, [max(cold_pages) + 1, layout.cold_page_bytes])
        ).cpu().numpy()
        for layer, role, offset, nbytes in layout.other_buffers:
            for block in range(blocks):
                stored = level_one[cold_pages[block], offset : offset + nbytes]
                assert np.array_equal(stored, data[(layer, role)][block])

        # (b) request 1 comes back: its pages are decoded into hot slots again.
        second.close()
        assert first.resume(stream.cuda_stream)
        stream.synchronize()
        for _, _, used_stream in calls["decode"]:
            torch.cuda.ExternalStream(used_stream).synchronize()
        decoded = np.concatenate([index for _, index, _ in calls["decode"]])
        assert sorted(decoded[:, 1].tolist()) == sorted(cold_pages)
        views, _ = buffer_views(first)
        for position, layer in enumerate(layers):
            for block in range(blocks):
                restored = views[(layer, "key")][block].cpu().numpy().reshape(tokens, 576)
                assert np.array_equal(restored, expected[block, position])
        for layer in index_layers:
            for block in range(blocks):
                restored = views[(layer, "index_key")][block].cpu().numpy()
                assert np.array_equal(restored, data[(layer, "index_key")][block])
        print(
            f"real manager: {hot_slots} hot slots, {cold_stats.total} level-1 slots of {layout.cold_page_bytes} B; "
            f"{len(calls['encode'])} encode calls ({len(encoded)} pages), {len(calls['decode'])} decode calls "
            f"({len(decoded)} pages)"
        )
    finally:
        for kv_cache in kv_caches:
            try:
                kv_cache.close()
            except Exception:  # already closed
                pass
        manager.clear_reusable_blocks()
        manager.shutdown()
