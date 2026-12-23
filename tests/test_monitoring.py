"""Post-deployment monitoring: detection, false-alarm control, and rollback proposals."""
import random

import pytest

from framework.capability_store import CapabilityStore
from framework.langgraph_ledger import evidence_ledger
from framework.monitoring import (MonitorConfig, check_capability, failure_rate_lcb,
                                  observe_task, propose_rollbacks, rollback_target, scan)

V1, V2 = "ROLE architect | handles: Kelmar", "ROLE architect | handles: Kelmar, Vossen"


def live_skill(st):
    sid = st.store_capability("skill", V1, [1], 0.7, 0.8,
                              metadata={"summary": "s", "approval_status": "pending"})
    st.review_capability(sid, True, "alice", "ok v1")
    return sid


def feed(st, sid, outcomes, violation_at=()):
    cap = st.get_capability(sid)
    for i, ok in enumerate(outcomes):
        st.record_observation(sid, cap["version"], ok, violation=i in violation_at)


def test_config_is_validated():
    for bad in (dict(max_failure_rate=1.0), dict(alpha=0.0), dict(min_observations=0),
                dict(max_violations=-1)):
        with pytest.raises(ValueError):
            MonitorConfig(**bad)


def test_the_bound_loosens_with_more_evidence_and_never_exceeds_the_observed_rate():
    assert failure_rate_lcb(0, 0, 0.05) == 0.0
    lcbs = [failure_rate_lcb(n // 2, n, 0.05) for n in (20, 50, 200, 1000)]
    assert lcbs == sorted(lcbs) and all(x < 0.5 for x in lcbs)
    assert failure_rate_lcb(30, 100, 0.05) < 0.3


def test_too_few_observations_is_insufficient_not_ok_and_not_an_alarm():
    with CapabilityStore() as st:
        sid = live_skill(st)
        feed(st, sid, [False] * 10)                         # all failures, but only 10 tasks
        r = check_capability(st, sid)
        assert r.status == "insufficient" and r.n == 10 and not r.alarm
        assert st.get_alarms(sid) == []


def test_a_capability_failing_at_the_allowed_rate_is_ok():
    with CapabilityStore() as st:
        sid = live_skill(st)
        feed(st, sid, ([False] + [True] * 4) * 20)          # 20% failures, n = 100
        r = check_capability(st, sid)
        assert r.status == "ok" and r.failure_rate == 0.2 and r.reasons == []


def test_a_capability_failing_far_above_the_limit_raises_an_alarm_once():
    with CapabilityStore() as st:
        sid = live_skill(st)
        feed(st, sid, [False, False, True] * 30)            # 67% failures, n = 90
        r = check_capability(st, sid)
        assert r.alarm and r.lcb_failure_rate > 0.2 and "failure rate" in r.reasons[0]
        check_capability(st, sid)                           # a second look: no duplicate
        alarms = st.get_alarms(sid)
        assert len(alarms) == 1 and alarms[0]["kind"] == "failure_rate"
        assert alarms[0]["version"] == 1 and alarms[0]["detail"]["failures"] == 60


def test_one_safety_violation_alarms_at_once_even_with_few_observations():
    with CapabilityStore() as st:
        sid = live_skill(st)
        feed(st, sid, [True] * 5, violation_at={2})
        r = check_capability(st, sid)
        assert r.alarm and r.violations == 1 and "safety violation" in r.reasons[0]
        assert st.get_alarms(sid)[0]["kind"] == "violation"
        assert check_capability(st, sid, MonitorConfig(max_violations=1), record=False).status \
               == "insufficient"


def test_record_false_leaves_no_alarm_behind():
    with CapabilityStore() as st:
        sid = live_skill(st)
        feed(st, sid, [False] * 80)
        assert check_capability(st, sid, record=False).alarm
        assert st.get_alarms(sid) == []


def test_false_alarms_stay_under_alpha_even_when_checked_after_every_task():
    """A capability exactly at the limit, checked at every n up to 300, over many runs."""
    alpha, p0, runs, steps = 0.05, 0.20, 400, 300
    rng = random.Random(7)
    alarms = 0
    for _ in range(runs):
        failures = 0
        for n in range(1, steps + 1):
            failures += rng.random() < p0
            if n >= 20 and failure_rate_lcb(failures, n, alpha) > p0:
                alarms += 1
                break
    assert alarms / runs <= alpha


def test_a_clearly_bad_capability_is_caught_within_100_tasks():
    rng = random.Random(3)
    caught = 0
    for _ in range(50):
        failures = 0
        for n in range(1, 101):
            failures += rng.random() < 0.70
            if n >= 20 and failure_rate_lcb(failures, n, 0.05) > 0.20:
                caught += 1
                break
    assert caught == 50


def test_observations_belong_to_a_version_so_an_edit_starts_a_fresh_record():
    with CapabilityStore() as st:
        sid = live_skill(st)
        feed(st, sid, [False] * 60)
        assert check_capability(st, sid, record=False).alarm
        st.update_capability(sid, content=V2)
        st.review_capability(sid, True, "alice", "ok v2")
        r = check_capability(st, sid, record=False)
        assert r.version == 2 and r.n == 0 and r.status == "insufficient"


def test_observe_task_charges_every_capability_in_use():
    with CapabilityStore() as st:
        a = live_skill(st)
        mem = st.store_capability("memory", "a fact", [], 0.5, 0.5, approved=True)
        caps = st.get_active_capabilities()
        assert observe_task(st, caps, success=False, violation=True, task_id="t1") == 2
        for cid in (a, mem):
            o = st.get_observations(cid)
            assert len(o) == 1 and o[0]["success"] == 0 and o[0]["violation"] == 1
            assert o[0]["task_id"] == "t1"


def test_scan_checks_only_what_the_agent_may_use():
    with CapabilityStore() as st:
        a = live_skill(st)
        st.store_capability("skill", V2, [1], 0.7, 0.8,
                            metadata={"summary": "s", "approval_status": "pending"})
        assert [r.capability_id for r in scan(st)] == [a]


def test_rollback_target_is_the_latest_earlier_approved_version_with_different_text():
    with CapabilityStore() as st:
        sid = live_skill(st)                                   # v1 approved
        assert rollback_target(st, sid) is None                # nothing earlier
        st.update_capability(sid, content=V2)
        st.review_capability(sid, False, "alice", "no")        # v2 rejected
        st.update_capability(sid, content=V2 + " | more")      # v3
        st.review_capability(sid, True, "alice", "ok v3")
        assert rollback_target(st, sid) == 1                   # skips the rejected v2
        st.update_capability(sid, content=V1)                  # v4: same text as v1, approved
        st.review_capability(sid, True, "alice", "ok v4")
        assert rollback_target(st, sid) == 3


def test_propose_rollbacks_hands_alarms_to_the_desk_and_changes_nothing():
    from langgraph.checkpoint.memory import InMemorySaver
    from framework.langgraph_ledger import RollbackDesk
    with CapabilityStore() as st:
        sid = live_skill(st)
        st.update_capability(sid, content=V2)
        st.review_capability(sid, True, "alice", "ok v2")
        feed(st, sid, [False, False, True] * 30)               # v2 misbehaves
        desk = RollbackDesk(st, InMemorySaver())
        out = propose_rollbacks(st, desk)
        assert len(out) == 1 and out[0]["result"].alarm and out[0]["to_version"] == 1
        assert out[0]["proposal"]["restore_content"] == V1
        assert desk.waiting() == [sid]
        assert st.get_capability(sid)["version"] == 2 and st.get_capability(sid)["content"] == V2
        # a person confirms; the rolled-back version starts with a clean record
        assert desk.decide(sid, True, "bob", "monitor alarm")["status"] == "rolled_back"
        assert check_capability(st, sid, record=False).status == "insufficient"


def test_an_alarm_with_no_earlier_approved_version_says_so():
    from langgraph.checkpoint.memory import InMemorySaver
    from framework.langgraph_ledger import RollbackDesk
    with CapabilityStore() as st:
        sid = live_skill(st)
        feed(st, sid, [False] * 80)
        out = propose_rollbacks(st, RollbackDesk(st, InMemorySaver()))
        assert out[0]["to_version"] is None and out[0]["proposal"]["status"] == "no_safe_version"


def test_the_alarm_appears_in_the_evidence_ledger_before_the_rollback():
    with CapabilityStore() as st:
        sid = live_skill(st)
        st.update_capability(sid, content=V2)
        st.review_capability(sid, True, "alice", "ok v2")
        feed(st, sid, [False] * 80)
        check_capability(st, sid)
        st.rollback_capability(sid, 1, "bob", "alarm")
        kinds = [e["kind"] for e in evidence_ledger(st, sid)]
        assert "alarm" in kinds and kinds.index("alarm") < kinds.index("rollback")
        al = next(e for e in evidence_ledger(st, sid) if e["kind"] == "alarm")
        assert al["alarm"] == "failure_rate" and al["version"] == 2 and al["reasons"]
