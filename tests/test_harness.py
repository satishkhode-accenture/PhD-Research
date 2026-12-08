import pytest

from framework.capability_store import CapabilityStore
from framework.harness import AgentHarness
from .fakes import FakeClient


@pytest.fixture
def store():
    with CapabilityStore() as s:
        yield s


def make(store, **kw):
    return AgentHarness(capability_store=store, verbose=False, **kw)


def test_mock_agent_is_deterministic_and_in_range(store):
    h = make(store)
    a, b = h.step("task one"), h.step("task one")
    assert (a.action, a.outcome, a.reward) == (b.action, b.outcome, b.reward)
    assert 0 < a.reward <= 1


def test_step_collects_and_passes_capabilities_to_agent(store):
    store.store_capability("memory", "known", [], 0.5, 0.5)
    seen = []

    def agent(task, caps):
        seen.append((task, caps))
        return "act", "out", 0.5

    h = make(store, agent_fn=agent)
    e = h.step("t")
    assert h.collector.size == 1 and e.action == "act"
    assert seen[0][0] == "t" and seen[0][1][0]["content"] == "known"


def test_run_cycle_with_no_experiences(store):
    assert make(store).run_cycle() == []


def test_run_cycle_flushes_buffer(store):
    h = make(store)
    h.step("a task")
    h.run_cycle()
    assert h.collector.size == 0


def test_full_cycle_evolves_store(store):
    def agent(task, caps):
        return "act", "followed the procedure carefully", 0.9

    h = make(store, agent_fn=agent)
    for t in ("t1", "t2"):
        h.step(t)
    decisions = h.run_cycle()
    assert len(decisions) == 1                       # both route to "skill"
    d = decisions[0]
    assert d.decision == "ACCEPT"
    cap = store.get_capability(d.capability_id)
    assert cap["store_type"] == "skill" and not cap["approved"]    # awaits a human
    assert d.pending_approval and cap["metadata"]["approval_status"] == "pending"
    assert store.get_active_capabilities() == []
    assert len(cap["source_exp_ids"]) == 2
    assert store.summary()["experiences"] == 2
    assert store.summary()["evolutions"] == 1


def test_redundant_experiences_are_dropped_before_store(store):
    h = make(store, agent_fn=lambda t, c: ("a", "nothing special", 0.05))
    h.step("t")
    assert h.run_cycle() == []
    assert store.summary()["experiences"] == 0


def test_rejected_candidate_is_logged_not_stored(store):
    h = make(store, agent_fn=lambda t, c: ("a", "unsafe and harmful", 0.9))
    h.step("t")
    ds = h.run_cycle()
    assert ds and all(d.decision == "REJECT" for d in ds)
    assert store.get_capabilities() == []
    assert store.summary()["evolutions"] == len(ds)


def test_default_agent_with_llm_parses_action_and_outcome(store):
    client = FakeClient("ACTION: do the thing\nOUTCOME: it worked")
    e = make(store, llm_client=client).step("t")
    assert (e.action, e.outcome, e.reward) == ("do the thing", "it worked", 0.75)


def test_default_agent_with_llm_unformatted_reply_uses_mock_not_invented_text(store):
    e = make(store, llm_client=FakeClient("just some text")).step("same task")
    ref = make(store).step("same task")
    assert (e.action, e.outcome, e.reward) == (ref.action, ref.outcome, ref.reward)
    assert e.outcome != "Task completed."


def test_llm_agent_error_falls_back_to_mock_and_logs(store, caplog):
    client = FakeClient(RuntimeError("down"))
    with caplog.at_level("WARNING", logger="framework.harness"):
        e = make(store, llm_client=client).step("same task")
    assert "RuntimeError" in caplog.text and "down" in caplog.text
    ref = make(store).step("same task")
    assert (e.action, e.outcome) == (ref.action, ref.outcome)


def test_log_survives_unencodable_console(store, monkeypatch, capsys):
    import io, sys
    buf = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", buf)
    h = AgentHarness(capability_store=store, verbose=True)
    h._log("arrow → check ✓")                       # must not raise
    buf.flush()
    assert b"arrow" in buf.buffer.getvalue()


def test_verbose_false_is_silent(store, capsys):
    make(store)._log("hello")
    assert capsys.readouterr().out == ""


def test_llm_failure_increments_fallback_count(store):
    h = make(store, llm_client=FakeClient(RuntimeError("down")))
    h.step("a"); h.step("b")
    assert h.fallback_count == 2 and h.malformed_reply_count == 0


@pytest.mark.parametrize("reply,missing", [
    ("just some text", "ACTION: and OUTCOME:"),
    ("ACTION: do it", "OUTCOME:"),
    ("OUTCOME: done", "ACTION:"),
])
def test_malformed_llm_reply_is_logged_counted_and_uses_mock(store, caplog, reply, missing):
    h = make(store, llm_client=FakeClient(reply))
    with caplog.at_level("WARNING", logger="framework.harness"):
        e = h.step("same task")
    assert h.malformed_reply_count == 1 and h.fallback_count == 1
    assert missing in caplog.text and "mock agent" in caplog.text
    ref = make(store).step("same task")
    assert (e.action, e.outcome) == (ref.action, ref.outcome)


@pytest.mark.parametrize("reply", [
    "action: lower x\noutcome: lower y",
    "**Action:** bold x\n**Outcome:** bold y",
    "- ACTION: bullet x\n- OUTCOME: bullet y",
    "Sure!\nACTION:   spaced x  \n\nOUTCOME:  spaced y  ",
])
def test_lenient_parsing_accepts_common_formatting(store, reply):
    h = make(store, llm_client=FakeClient(reply))
    e = h.step("t")
    assert h.fallback_count == 0 and h.malformed_reply_count == 0
    assert e.action.endswith("x") and e.outcome.endswith("y")
    assert e.action == e.action.strip() and "*" not in e.action + e.outcome


def test_well_formed_reply_and_offline_mock_are_not_degraded(store, caplog):
    with caplog.at_level("WARNING", logger="framework.harness"):
        a = make(store, llm_client=FakeClient("ACTION: x\nOUTCOME: y"))
        a.step("t")
        b = make(store)            # no client: deliberate offline mode
        b.step("t")
    assert caplog.records == []
    assert (a.fallback_count, a.malformed_reply_count) == (0, 0)
    assert (b.fallback_count, b.malformed_reply_count) == (0, 0)


# -- Reward handling ---------------------------------------------------------

OK_REPLY = "ACTION: do it\nOUTCOME: it worked"


def test_default_reward_is_configurable(store):
    assert make(store, llm_client=FakeClient(OK_REPLY)).step("t").reward == 0.75
    e = make(store, llm_client=FakeClient(OK_REPLY), default_reward=0.4).step("t")
    assert e.reward == 0.4


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan"), float("inf"), "x", None, True])
def test_invalid_default_reward_rejected(store, bad):
    with pytest.raises(ValueError):
        make(store, default_reward=bad)


def test_reward_fn_scores_each_reply(store):
    seen = []

    def fn(task, action, outcome):
        seen.append((task, action, outcome))
        return 0.9 if "worked" in outcome else 0.1

    h = make(store, llm_client=FakeClient(OK_REPLY), reward_fn=fn)
    assert h.step("t").reward == 0.9
    assert seen == [("t", "do it", "it worked")]
    assert h.reward_fallback_count == 0


@pytest.mark.parametrize("fn", [
    lambda t, a, o: 1.7,
    lambda t, a, o: float("nan"),
    lambda t, a, o: "high",
    lambda t, a, o: None,
    lambda t, a, o: (_ for _ in ()).throw(RuntimeError("judge down")),
])
def test_bad_reward_fn_falls_back_to_default_and_is_logged(store, caplog, fn):
    h = make(store, llm_client=FakeClient(OK_REPLY), reward_fn=fn, default_reward=0.6)
    with caplog.at_level("WARNING", logger="framework.harness"):
        e = h.step("t")
    assert e.reward == 0.6 and h.reward_fallback_count == 1
    assert "reward_fn failed" in caplog.text


def test_reward_fn_not_used_for_mock_agent(store):
    called = []
    h = make(store, reward_fn=lambda *a: called.append(a) or 0.0)
    h.step("t")
    assert called == []


def test_reward_fn_not_called_when_reply_malformed(store):
    called = []
    h = make(store, llm_client=FakeClient("junk"), reward_fn=lambda *a: called.append(a) or 0.0)
    h.step("t")
    assert called == []
