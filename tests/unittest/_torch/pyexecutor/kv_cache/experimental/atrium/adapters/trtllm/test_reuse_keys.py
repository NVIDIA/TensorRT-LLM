"""Reuse keys with the engine's extra keys: a prompt's multimodal items enter its chain keys, so two prompts with equal
token ids but different images part at the first block an image touches; a text-only prompt's keys are unchanged."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import reuse as R  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402

TOK = (np.arange(1, 401) % 50).astype(np.int64)  # 100 blocks of 4


def keys(tokens=TOK, salt=None, n=100, tpb=4):
    return P.key_list(P.chain_keys(tokens, tpb, n, salt))


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


# ------------------------------------------------------------------------------------------- protocol
def test_text_only_keys_are_unchanged():
    assert keys(salt=P.Reuse()) == keys()
    assert keys(salt=P.Reuse(b"lora:3")) == keys(salt=b"lora:3")
    assert keys(salt=P.Reuse(None, ((10, 0, b"x", 0),))) == keys()  # (an empty span)


def test_items_part_the_chain_at_their_first_block():
    a = keys(salt=P.Reuse(None, ((41, 20, b"image A", 0),)))
    b = keys(salt=P.Reuse(None, ((41, 20, b"image B", 0),)))
    assert first_diff(a, keys()) == 10  # (token 41 is in block 10)
    assert first_diff(a, b) == 10 and all(x != y for x, y in zip(a[10:], b[10:]))
    assert a == keys(salt=P.Reuse(None, ((41, 20, b"image A", 0),)))
    # the scope still separates
    assert first_diff(a, keys(salt=P.Reuse(b"salt:s", ((41, 20, b"image A", 0),)))) == 0


def test_the_position_in_the_item_counts():
    """An item split by text: its second run continues the item's positions, so the same run alone (offset 0) is
    another content."""
    whole = P.Reuse(None, ((40, 8, b"v", 0), (60, 8, b"v", 8)))
    other = P.Reuse(None, ((40, 8, b"v", 0), (60, 8, b"v", 0)))
    assert first_diff(keys(salt=whole), keys(salt=other)) == 15


def test_spans_past_the_blocks_and_extra_tokens_never_equal_token_ids():
    assert keys(salt=P.Reuse(None, ((398, 50, b"tail", 0),)), n=99) == keys(n=99)  # (beyond the keyed blocks)
    flat = TOK.astype(np.uint64).copy()
    P._with_extra(flat, ((0, 400, b"all", 0),))
    assert (flat >= np.uint64(1 << 63)).all()


# ------------------------------------------------------------------------------------------- the adapter
def test_a_text_request_keeps_its_plain_salt():
    for lora, salt, want in ((None, None, None), (3, None, b"lora:3"), (None, "s", b"salt:s"),
                             (3, "s", b"lora:3|salt:s")):
        req = SimpleNamespace(lora_task_id=lora, cache_salt=salt, multimodal_hashes=None)
        assert R.of_request(req) == want


H1, H2 = [1, -2, 3, 4, 5, 6, 7, 8], [9, 9, 9, 9, 9, 9, 9, -9]


def test_contiguous_items_become_spans():
    req = SimpleNamespace(lora_task_id=None, cache_salt=None, multimodal_hashes=[H1, H2],
                          multimodal_positions=[5, 30], multimodal_lengths=[10, 4])
    got = R.of_request(req)
    assert got == P.Reuse(None, ((5, 10, R.digest(H1), 0), (30, 4, R.digest(H2), 0)))
    assert R.digest(H1) == b"".join(v.to_bytes(4, "big", signed=True) for v in H1)  # (the engine's digest bytes)
    # hashes without positions: the engine keys those blocks by their token ids, and so does atrium
    assert R.of_request(SimpleNamespace(lora_task_id=None, cache_salt=None, multimodal_hashes=[H1])) is None


def test_an_item_split_by_text_continues_its_offsets():
    req = SimpleNamespace(lora_task_id=None, cache_salt="s", multimodal_hashes=[H1, H2],
                          multimodal_item_run_cu_offsets=np.array([0, 2, 3]), multimodal_run_positions=[1, 4, 9],
                          multimodal_run_lengths=[2, 2, 3], multimodal_positions=[1, 9], multimodal_lengths=[5, 3])
    d1, d2 = R.digest(H1), R.digest(H2)
    assert R.of_request(req) == P.Reuse(b"salt:s", ((1, 2, d1, 0), (4, 2, d1, 2), (9, 3, d2, 0)))


def test_enqueue_and_activation_give_the_same_identity():
    """A staged landing is bound to its request at activation only when the identities are equal."""
    mm = dict(multimodal_hashes=[H1], multimodal_positions=[8], multimodal_lengths=[16])
    act = R.of_request(SimpleNamespace(lora_task_id=7, cache_salt=None, **mm))
    enq = R.of_enqueued(SimpleNamespace(multimodal_input=SimpleNamespace(**mm)), 7, None)
    assert act == enq and isinstance(act, P.Reuse)
    assert R.of_enqueued(SimpleNamespace(), None, "s") == b"salt:s"


# ------------------------------------------------------------------------------------------- engine flow
def test_equal_tokens_with_another_image_resume_before_it():
    """Ranks, service and directory: the same prompt tokens with another image resume only up to the image's first
    block (the snapshot's rewind tail serves it); with the same image they resume whole. Each turn runs on a rank
    whose own reuse tree has no part of the prompt (the fake engine keys by token ids)."""
    import test_trtllm_flow as flow
    from fake_kvcm import TPB

    d = flow.Deployment(ctx_nodes=1, gen_nodes=0, per_node=4)
    tokens = flow.toks(5, 81)  # 20 blocks
    k = (len(tokens) - 1) // TPB

    def turn(rank, image):
        ident = P.Reuse(None, ((76, 4, image, 0),)) if image else None  # (an item in block 19)
        for i, key in enumerate(P.key_list(P.chain_keys(np.asarray(tokens, np.int64), TPB, k, ident))):
            d.tokens_of_key[key] = (tokens, i)  # (what the deployment's check reads each block's bytes by)
        orig = rank.exec_admit
        rank.exec_admit = lambda rid, ref, t, n, scope, salt, *a: orig(rid, ref, t, n, scope, ident, *a)
        try:
            rid, _, c, m = d.ctx_request(rank, tokens)
        finally:
            rank.exec_admit = orig
        d.ctx_free(rank, rid, c)
        d.check()
        return m

    assert turn(d.ctx(0), b"image A") == 0
    assert turn(d.ctx(1), b"image B") == k - 1
    assert turn(d.ctx(2), b"image A") == k
    assert turn(d.ctx(3), None) == k - 1  # (the text-only reading of the same tokens is a third content)
