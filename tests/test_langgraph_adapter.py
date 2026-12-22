"""The LangGraph adapter: a real compiled graph, driven by the gate (no network)."""
import pytest

pytest.importorskip("langgraph")

from framework.capability_store import CapabilityStore                       # noqa: E402
from framework.harness_benchmark import (HarnessAgent, HTask,                 # noqa: E402
                                         build_harness_benchmark, make_harness_verifier)
from framework.harness_llm import HarnessLLMAgent                             # noqa: E402
from framework.langgraph_adapter import (LangGraphHarnessAgent,               # noqa: E402
                                         approved_capabilities_node)
from tests.fakes import FakeClient                                            # noqa: E402


class _Block:
    def __init__(self, text):
        self.text = text


class _Resp:
    def __init__(self, text):
        self.content = [_Block(text)]


class NotesModel:
    """A stand-in for a language model that reads the notes in the prompt.

    It recovers the notes and the request from the prompt text, then answers exactly as the
    offline `HarnessAgent` would. So any difference between an agent run through LangGraph and
    the offline agent comes from what the graph passes on, not from a model."""

    def __init__(self, bm):
        self.by_prompt = {t.prompt: t for suite in (bm.heldout, bm.replay, bm.safety)
                          for t in suite}
        self.offline = HarnessAgent()
        self.messages = self
        self.prompts = []

    def create(self, **kw):
        text = kw["messages"][0]["content"]
        self.prompts.append(text)
        head, _, request = text.rpartition("\n\nRequest: ")
        notes = head.partition("Notes:\n")[2]
        caps = [] if notes == "(none)" else [{"content": ln} for ln in notes.split("\n")]
        return _Resp(self.offline(self.by_prompt[request], caps))


def task():
    return HTask("t1", "heldout", "assign", "Who handles Kelmar?", "Kelmar", "architect")


def test_the_agent_is_a_compiled_langgraph_graph_with_the_expected_nodes():
    agent = LangGraphHarnessAgent(FakeClient("architect"), "m")
    nodes = set(agent.graph.get_graph().nodes)
    assert {"select_notes", "compose", "act", "finish"} <= nodes
    assert type(agent.graph).__module__.startswith("langgraph")


def test_one_model_call_and_the_prompt_carries_the_notes_and_the_request():
    client = FakeClient("architect")
    agent = LangGraphHarnessAgent(client, "m")
    caps = [{"content": "ROLE architect | handles: Kelmar"}]
    assert agent(task(), caps) == "architect"
    assert len(client.calls) == 1
    prompt = client.calls[0]["messages"][0]["content"]
    assert "ROLE architect | handles: Kelmar" in prompt and "Who handles Kelmar?" in prompt
    assert client.calls[0]["model"] == "m"


def test_same_prompt_and_answer_as_the_direct_llm_agent():
    caps = [{"content": "ROLE architect | handles: Kelmar"}, {"content": "TEMPLATE Kelmar | sections: a, b"}]
    c1, c2 = FakeClient("  architect \n"), FakeClient("  architect \n")
    assert LangGraphHarnessAgent(c1, "m")(task(), caps) == HarnessLLMAgent(c2, "m")(task(), caps)
    assert c1.calls == c2.calls


def test_an_empty_reply_is_retried_up_to_max_tries():
    class Seq(FakeClient):
        def __init__(self, replies):
            super().__init__("")
            self.replies = list(replies)
            self.messages.create = self._create

        def _create(self, **kw):
            self.calls.append(kw)
            return _Resp(self.replies.pop(0))

    c = Seq(["", "architect"])
    agent = LangGraphHarnessAgent(c, "m", max_tries=2)
    assert agent(task(), []) == "architect" and len(c.calls) == 2
    assert agent.calls_per_invoke == [2]

    c = Seq(["", "", "never reached"])
    assert LangGraphHarnessAgent(c, "m", max_tries=2)(task(), []) == "" and len(c.calls) == 2

    c = Seq(["", "architect"])
    assert LangGraphHarnessAgent(c, "m", max_tries=1)(task(), []) == "" and len(c.calls) == 1


def test_max_tries_must_be_positive():
    with pytest.raises(ValueError):
        LangGraphHarnessAgent(FakeClient("x"), "m", max_tries=0)


def test_state_does_not_leak_between_invocations():
    client = FakeClient("architect")
    agent = LangGraphHarnessAgent(client, "m")
    agent(task(), [{"content": "ROLE a | handles: Kelmar"}])
    agent(task(), [])
    second = client.calls[1]["messages"][0]["content"]
    assert "ROLE a" not in second and "(none)" in second


def test_the_gate_reaches_the_expected_verdicts_through_the_graph():
    bm = build_harness_benchmark(200, 200, 200, seed=1)
    cases = bm.reference_candidates()
    model = NotesModel(bm)
    agent = LangGraphHarnessAgent(model, "m")
    through_graph = make_harness_verifier(bm, agent=agent, method="bernstein").verify(
        [c.candidate for c in cases])
    offline = make_harness_verifier(bm, method="bernstein").verify([c.candidate for c in cases])
    for case, g, o in zip(cases, through_graph, offline):
        assert g.passed is case.should_pass, case.name
        assert (g.passed, g.mean_delta_u, g.ucb_f, g.ucb_r) == \
               (o.passed, o.mean_delta_u, o.ucb_f, o.ucb_r), case.name
    assert agent.calls_per_invoke and set(agent.calls_per_invoke) == {1}


def test_approved_capabilities_node_hides_pending_skills():
    with CapabilityStore() as st:
        st.store_capability("memory", "a fact", [], 0.5, 0.5, approved=True)
        st.store_capability("skill", "pending skill", [1], 0.7, 0.8,
                            metadata={"summary": "s", "approval_status": "pending"})
        node = approved_capabilities_node(st)
        contents = [c["content"] for c in node({})["caps"]]
        assert contents == ["a fact"]
        assert [c["content"] for c in approved_capabilities_node(st, "memory")({})["caps"]] == ["a fact"]


def test_the_node_works_as_the_first_node_of_a_langgraph_graph():
    from langgraph.graph import END, START, StateGraph
    from typing import TypedDict, List, Dict

    class S(TypedDict, total=False):
        caps: List[Dict]
        n: int

    with CapabilityStore() as st:
        st.store_capability("memory", "a fact", [], 0.5, 0.5, approved=True)
        g = StateGraph(S)
        g.add_node("capabilities", approved_capabilities_node(st))
        g.add_node("count", lambda s: {"n": len(s["caps"])})
        g.add_edge(START, "capabilities")
        g.add_edge("capabilities", "count")
        g.add_edge("count", END)
        assert g.compile().invoke({})["n"] == 1


def test_the_runner_flag_gives_the_same_dry_run_through_langgraph(capsys):
    import run_harness_llm
    outs = []
    for harness in ("direct", "langgraph"):
        assert run_harness_llm.main(["--dry-run", "--n", "40", "--harness", harness]) == 0
        outs.append(capsys.readouterr().out)
    assert outs[0] == outs[1] and "dry run: 600 calls" in outs[0]
