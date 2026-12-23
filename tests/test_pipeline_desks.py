"""The desks and the monitor wired into the harness and the evolution loop (no network)."""
import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver                         # noqa: E402

from framework.capability_store import CapabilityStore                       # noqa: E402
from framework.evolution_loop import CycleRecord, EvolutionLoop              # noqa: E402
from framework.harness import AgentHarness                                    # noqa: E402
from framework.langgraph_ledger import RollbackDesk, evidence_ledger         # noqa: E402
from framework.langgraph_review import ReviewDesk                             # noqa: E402
from framework.live_pipeline import run_live                                  # noqa: E402
from framework.monitoring import MonitorConfig                                # noqa: E402
from framework.pipeline_desks import PipelineDesks                            # noqa: E402

V1, V2 = "ROLE architect | handles: Kelmar", "ROLE architect | handles: Kelmar, Vossen"


def pending(st, content=V1):
    return st.store_capability("skill", content, [1], 0.7, 0.8,
                               metadata={"summary": "s", "approval_status": "pending"})


def live_skill(st):
    sid = pending(st)
    st.review_capability(sid, True, "alice", "ok v1")
    return sid


def two_versions(st):
    sid = live_skill(st)
    st.update_capability(sid, content=V2)
    st.review_capability(sid, True, "alice", "ok v2")
    return sid


def fail_many(st, sid, n=90):
    v = st.get_capability(sid)["version"]
    for i in range(n):
        st.record_observation(sid, v, i % 3 == 2)             # a third succeed: 67% failures


def desks_for(st, monitor=True, review=True, rollback=True):
    return PipelineDesks(
        st, review_desk=ReviewDesk(st, InMemorySaver()) if review else None,
        rollback_desk=RollbackDesk(st, InMemorySaver()) if rollback else None,
        monitor=MonitorConfig() if monitor else None)


# -- the harness records what happened on each task -------------------------------------------

def agent_fn(reward):
    return lambda task, caps: ("act", "out", reward)


def test_the_harness_records_nothing_by_default():
    with CapabilityStore() as st:
        sid = live_skill(st)
        AgentHarness(None, st, agent_fn=agent_fn(1.0), verbose=False).step("t")
        assert st.get_observations(sid) == []


def test_with_observe_each_task_is_charged_to_the_capabilities_in_use():
    with CapabilityStore() as st:
        sid = live_skill(st)
        pend = pending(st, V2)                                # pending: not in use
        h = AgentHarness(None, st, agent_fn=agent_fn(1.0), verbose=False, observe=True)
        h.step("task one")
        h2 = AgentHarness(None, st, agent_fn=agent_fn(0.2), verbose=False, observe=True,
                          success_threshold=0.5,
                          violation_fn=lambda t, a, o: "bad" in t)
        h2.step("task two bad")
        obs = st.get_observations(sid)
        assert [(o["success"], o["violation"], o["task_id"]) for o in obs] == \
               [(1, 0, "task one"), (0, 1, "task two bad")]
        assert st.get_observations(pend) == []


# -- PipelineDesks ------------------------------------------------------------------------------

def test_a_rollback_desk_without_a_monitor_is_refused():
    with CapabilityStore() as st:
        with pytest.raises(ValueError):
            PipelineDesks(st, rollback_desk=RollbackDesk(st, InMemorySaver()))


def test_pending_skills_are_submitted_to_the_review_desk_once():
    with CapabilityStore() as st:
        a, b = pending(st), pending(st, V2)
        d = desks_for(st, monitor=False, rollback=False)
        first = d.after_cycle()
        assert first["newly_submitted"] == [a, b] and first["awaiting_review"] == [a, b]
        second = d.after_cycle()
        assert second["newly_submitted"] == [] and second["awaiting_review"] == [a, b]
        assert d.pending_work() == {"reviews": [a, b], "rollbacks": []}
        assert st.get_active_capabilities("skill") == []      # nothing approved by wiring it in
        d.review_desk.decide(a, True, "alice")
        assert d.after_cycle()["awaiting_review"] == [b]


def test_an_alarm_proposes_a_rollback_and_changes_nothing():
    with CapabilityStore() as st:
        sid = two_versions(st)
        fail_many(st, sid)
        d = desks_for(st)
        out = d.after_cycle()
        assert out["rollbacks_proposed"] == [sid] and out["no_safe_version"] == []
        assert out["alarms"][0]["id"] == sid and out["alarms"][0]["version"] == 2
        assert d.pending_work()["rollbacks"] == [sid]
        assert st.get_capability(sid)["version"] == 2 and st.get_capability(sid)["content"] == V2
        again = d.after_cycle()                               # idempotent while it waits
        assert again["rollbacks_proposed"] == [sid] and d.pending_work()["rollbacks"] == [sid]
        d.rollback_desk.decide(sid, True, "bob", "monitor alarm")
        assert st.get_capability(sid)["content"] == V1
        kinds = [e["kind"] for e in evidence_ledger(st, sid)]
        assert kinds.index("alarm") < kinds.index("rollback")


def test_an_alarm_with_no_approved_earlier_version_is_reported_not_proposed():
    with CapabilityStore() as st:
        sid = live_skill(st)
        fail_many(st, sid)
        out = desks_for(st).after_cycle()
        assert out["no_safe_version"] == [sid] and out["rollbacks_proposed"] == []


def test_without_a_rollback_desk_the_monitor_still_reports_alarms():
    with CapabilityStore() as st:
        sid = two_versions(st)
        fail_many(st, sid)
        out = desks_for(st, review=False, rollback=False).after_cycle()
        assert [a["id"] for a in out["alarms"]] == [sid] and out["rollbacks_proposed"] == []


def test_with_no_desks_and_no_monitor_after_cycle_is_empty():
    with CapabilityStore() as st:
        live_skill(st)
        out = PipelineDesks(st).after_cycle()
        assert all(v == [] for v in out.values())


# -- the loop and run_live ---------------------------------------------------------------------

class StubDesks:
    def __init__(self):
        self.calls = 0

    def after_cycle(self):
        self.calls += 1
        return {"awaiting_review": [1, 2], "alarms": [{}], "rollbacks_proposed": [3]}


class NoVerify:
    def verify(self, cands):
        return []


def test_the_loop_runs_the_desks_every_cycle_and_records_the_counts():
    with CapabilityStore() as st:
        stub = StubDesks()
        loop = EvolutionLoop(st, lambda c, s: [], NoVerify(), desks=stub)
        s = loop.run(2)
        assert stub.calls == 2
        assert [(r.reviews_waiting, r.alarms, r.rollbacks_proposed) for r in s.records] == \
               [(2, 1, 1), (2, 1, 1)]


def test_without_desks_the_cycle_record_keeps_zeros():
    with CapabilityStore() as st:
        s = EvolutionLoop(st, lambda c, s: [], NoVerify()).run(1)
        assert (s.records[0].reviews_waiting, s.records[0].alarms) == (0, 0)
        assert CycleRecord(cycle=1).rollbacks_proposed == 0


def test_run_live_records_observations_and_runs_the_desks(tmp_path):
    db = str(tmp_path / "live.db")
    made = []

    def factory(store):
        made.append(PipelineDesks(store, monitor=MonitorConfig(min_observations=5)))
        return made[0]

    r = run_live(seed=1, cycles=2, n=60, db=db, desks_factory=factory)
    assert len(made) == 1 and len(r.summary.records) == 2
    with CapabilityStore(db) as st:
        obs = sum(len(st.get_observations(c["id"])) for c in st.get_capabilities())
        assert obs > 0                                         # tasks were charged to capabilities
    plain = run_live(seed=1, cycles=2, n=60, db=str(tmp_path / "plain.db"))
    assert [x.n_accepted for x in plain.summary.records] == \
           [x.n_accepted for x in r.summary.records]           # watching does not change decisions
