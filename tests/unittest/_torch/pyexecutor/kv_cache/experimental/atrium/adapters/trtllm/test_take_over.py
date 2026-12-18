"""Taking a finished request's cache over.

Root cause of 'negative dimensions' on the pool thread: TensorRT-LLM's free_resources detaches the cache from its index
slot right after take_over returns True (KVCacheManagerV2._detach_index_slot -> set_base_page_index_buf(None) replaces
the page-index buffer under the manager's lock), while KvCache.get_base_page_indices reads that buffer with no lock. The
pool thread built the hold from get_base_page_indices after the executor's take_over had returned, so a read could race
the swap and see a half-replaced buffer. The fake models it: a detached cache's page indices cannot be read
(test_trtllm_flow's harness detaches after every take_over, as TensorRT-LLM does).

Fail-safe: whatever goes wrong while taking a cache over leaves the directory consistent: the rank lets go of the
pages (or declines the cache: the engine frees it) and reports the slots its report named as lost; the directory
forgets its copies there (cutting their chains), so nothing is planned from pages the rank does not hold."""
from test_trtllm_flow import FA, Deployment, _turn, toks


def _gen_world():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True)
    return d, d.ctx(0), d.ctx(1), d.gen(0)


def _free_or_evictable(kv):
    """Pages of FA no one holds."""
    return len(kv.free[FA]) + sum(1 for (lg, _), p in kv.pages.items() if lg == FA and p.holders == 0)


def test_hold_slots_are_read_before_take_over_returns():
    """The hold's slots come from take_over (executor thread), so the pool thread never reads the page indices of a
    cache TensorRT-LLM has detached: every turn's hold is made and tracked (the harness's check: held = tracked)."""
    d, r0, r1, g = _gen_world()
    conv = toks(2101, 41)
    _turn(d, r0, g, conv)
    assert g.counters["holds"] == 1 and not g.counters.get("adopt_failed") and not g.counters.get("errors")
    assert _turn(d, r1, g, conv + toks(2102, 9)) == 10  # read back from the gen's hold
    d.check()


def test_gen_hold_failure_drops_the_gen_main_copy():
    """The hold cannot be made (any exception): the cache closes (its pages go back to the KV cache manager), the
    rank reports the claimed slots lost, and the directory drops its main copies there. The next turn computes
    instead of landing pages the KV cache manager may already have given to another request (the checksum mismatches
    seen that way were all read from a gen whose hold had failed)."""
    d, r0, r1, g = _gen_world()
    conv = toks(2201, 41)
    real = g.be.hold
    g.be.hold = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("hold failed"))
    _turn(d, r0, g, conv)
    g.be.hold = real
    assert g.counters["adopt_failed"] == 1 and g.counters["errors"] == 1 and not g._holds
    assert _free_or_evictable(g.be.k) == g.be.k.num_slots[FA], "the cache was closed"
    svc = d.svc
    st = svc.core.ls[svc.parts[g.cfg.name].loc]
    assert svc.counters["lost_reports"] == 1 and svc.counters["lost_blocks_dropped"] == 10
    assert not any(c.loc is st for run in svc.core.lru_runs for c in run.ext), "no copy left on the gen"
    d.check()
    misses = svc.counters["plan_misses"]
    assert _turn(d, r1, g, conv + toks(2202, 9)) == 0 and svc.counters["plan_misses"] == misses + 1
    assert not any(r.counters.get("checksum_bad") for r in d.ranks.values())
    d.check()


def test_take_over_declined_when_the_slots_cannot_be_read():
    """take_over itself cannot read the slots (or they name no page): atrium declines, the engine frees the cache,
    and the rank reports the claimed slots lost."""
    d, r0, r1, g = _gen_world()
    conv = toks(2301, 41)
    rid, ref, c, _ = d.ctx_request(r0, conv, expect_gen=True)
    grid, gc = d.handoff(r0, c, g, ref, conv)
    d.ctx_free(r0, rid, c)
    real = g.be.cache_slots
    g.be.cache_slots = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("unreadable"))
    took = g.exec_adopt(grid, gc)
    g.be.cache_slots = real
    assert took is False and g.counters["error_adopt_slots"] == 1
    g.be.k.close(gc)  # (the engine closes what atrium declined)
    d.pump()
    assert g.counters["adopt_refused"] == 1 and d.svc.counters["lost_blocks_dropped"] == 10
    d.check()
    # slots that name no page: declined too
    conv2 = toks(2302, 41)
    rid, ref, c, _ = d.ctx_request(r0, conv2, expect_gen=True)
    grid, gc = d.handoff(r0, c, g, ref, conv2)
    d.ctx_free(r0, rid, c)
    gc.fa[3] = -1
    assert g.exec_adopt(grid, gc) is False and g.counters["adopt_slots_bad"] == 1
    d.pump()
    assert g.counters["adopt_refused"] == 2
    d.check()


def test_ctx_hold_failure_reports_its_prefill_slots_lost():
    """The ctx's hand-off hold fails before the gen's claim: the ctx's copies are forgotten; the late claim finds
    nothing to take over and the gen keeps nothing; the next turn computes."""
    d, r0, r1, g = _gen_world()
    conv = toks(2401, 41)
    rid, ref, c, _ = d.ctx_request(r0, conv, expect_gen=True)
    real = r0.be.hold
    r0.be.hold = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("hold failed"))
    d.ctx_free(r0, rid, c)
    r0.be.hold = real
    assert r0.counters["adopt_failed"] == 1 and not r0._holds
    assert d.svc.counters["lost_blocks_dropped"] == 10
    grid, gc = d.handoff(r0, c, g, ref, conv)
    d.gen_end(g, grid, gc)
    d.check()
    misses = d.svc.counters["plan_misses"]
    assert _turn(d, r1, g, conv + toks(2402, 9)) == 0 and d.svc.counters["plan_misses"] == misses + 1
    d.check()


def test_a_failing_job_is_counted_logged_and_the_pass_goes_on():
    """A pool-thread job that raises is counted (per place and in all, stats line `errors`) and logged with its
    traceback (the first 20 per place); the other jobs of the pass run."""
    d, r0, r1, g = _gen_world()
    logged = []
    g.cfg.log = type("L", (), {"error": lambda self, m: logged.append(m), "warning": lambda self, m: None,
                               "info": lambda self, m: None})()
    real = g._job_claim
    g._job_claim = lambda gr: (_ for _ in ()).throw(ValueError("claim job"))
    conv = toks(2501, 41)
    rid, ref, c, _ = d.ctx_request(r0, conv, expect_gen=True)
    grid, gc = d.handoff(r0, c, g, ref, conv)
    g._job_claim = real
    assert g.counters["error_job_claim"] == 1 and g.counters["errors"] == 1 and g.counters["pump_error"] == 0
    assert any("job_claim" in m and "Traceback" in m for m in logged), logged
    assert "errors 1" in g.stats_line()
    # the request goes on without a claim: its GEN_DONE is untracked, nothing is kept on the gen
    d.ctx_free(r0, rid, c)
    d.gen_end(g, grid, gc)
    d.check()
    assert d.svc.counters["gen_done_untracked"] == 1
