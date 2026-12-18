"""A restarted group's declarations must fit its restored location and end its previous process."""
from fake_participants import BUFS, PB, World, hello, keys_of
from test_ctx_groups import stage

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P


def _waiting_group():
    stages = [stage(0), stage(1)]
    for h in stages:
        h['capabilities'][P.CAP_LONG_QUEUES] = 3600.0
    w = World(stages + [hello('gen0', 'gen', 'b', 0, kv_bufs=BUFS)], gen_pool=True)
    k = keys_of(7, 8)
    w.turn('s0', 'gen0', 'first', k)
    assert w.admit('s0', 'waiting', k)['loads']
    return w, w.svc.reqs['waiting'].lease


def test_a_smaller_restarted_group_does_not_restore_its_old_capacity():
    """A group has 100 slots; both processes restart with 50. It currently sends READY with capacity 100;
    it must refuse the changed layout or restore only the 50 declared logical slots."""
    w, _ = _waiting_group()
    loc = w.loc('s0')
    for i in range(2):
        h = stage(i, boot=f's{i}-smaller')
        h['groups'][0]['num_slots'] = 50
        h['pool_capacity']['0'] = 50 * PB // 2
        w.send(f's{i}', h)
    assert w.core.ls[loc].lost or w.core.ls[loc].cap['lg0'] == 50 * PB


def test_a_group_cannot_restore_a_location_with_different_logical_page_bytes():
    """A group's location counts 64-byte logical pages; both new boots declare 128 bytes. It currently sends
    READY against the old 64-byte location; the incompatible declarations must leave the location unavailable."""
    w, _ = _waiting_group()
    loc = w.loc('s0')
    for i in range(2):
        h = stage(i, boot=f's{i}-changed')
        h['kv_logical']['0'] = 2 * PB
        w.send(f's{i}', h)
    assert w.core.ls[loc].lost


def test_refusing_a_new_boot_also_loses_the_previous_group_and_its_lease():
    """A live group holds a queued plan's source lease; a member's new boot has incompatible KV buffers. The
    service currently refuses it but leaves the old group live; the old incarnation and its lease must end."""
    w, lease = _waiting_group()
    h = stage(1, boot='s1-incompatible')
    h['kv_bufs']['kv.2'] = 17
    out = w.send('s1', h)
    assert w.to('s1', P.REFUSED, out)
    assert w.svc.parts['s1'].lost and w.core.ls[w.loc('s0')].lost and lease.released


def test_partial_rejoin_cannot_complete_with_a_member_that_already_left_again():
    """A lost group's replacement leader says hello, then BYE before its peer returns. Its acknowledgement
    currently survives and restores the departed member; the location must stay lost and send no READY."""
    w, _ = _waiting_group()
    loc = w.loc('s0')
    w.send('s1', {'t': P.BYE})
    w.send('s0', stage(0, boot='s0-returned'))
    w.send('s0', {'t': P.BYE})
    out = w.send('s1', stage(1, boot='s1-returned'))
    assert all(w.svc.parts[f's{i}'].lost for i in range(2))
    assert w.core.ls[loc].lost and not any(m['t'] == P.READY for _, m in out)
