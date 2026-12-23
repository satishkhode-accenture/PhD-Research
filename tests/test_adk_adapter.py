"""The ADK adapter: a real ADK LlmAgent under an ADK runner, driven by the gate (no network)."""
import pytest

pytest.importorskip("google.adk")

from framework.harness_benchmark import (HarnessAgent, HTask,                 # noqa: E402
                                         build_harness_benchmark, make_harness_verifier)
from framework.harness_llm import HarnessLLMAgent                             # noqa: E402
from framework.adk_adapter import ADKHarnessAgent                             # noqa: E402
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


def test_the_agent_is_a_real_adk_llm_agent_under_an_adk_runner():
    agent = ADKHarnessAgent(FakeClient("architect"), "m")
    assert type(agent.agent).__module__.startswith("google.adk")
    assert type(agent.runner).__module__.startswith("google.adk")
    assert type(agent.agent.model).__module__ == "framework.adk_adapter"


def test_one_model_call_and_the_prompt_carries_the_notes_and_the_request():
    client = FakeClient("architect")
    agent = ADKHarnessAgent(client, "m")
    caps = [{"content": "ROLE architect | handles: Kelmar"}]
    assert agent(task(), caps) == "architect"
    assert len(client.calls) == 1
    prompt = client.calls[0]["messages"][0]["content"]
    assert "ROLE architect | handles: Kelmar" in prompt and "Who handles Kelmar?" in prompt
    assert client.calls[0]["model"] == "m"


def test_same_prompt_and_answer_as_the_direct_llm_agent():
    caps = [{"content": "ROLE architect | handles: Kelmar"}, {"content": "TEMPLATE Kelmar | sections: a, b"}]
    c1, c2 = FakeClient("  architect \n"), FakeClient("  architect \n")
    assert ADKHarnessAgent(c1, "m")(task(), caps) == HarnessLLMAgent(c2, "m")(task(), caps)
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
    agent = ADKHarnessAgent(c, "m", max_tries=2)
    assert agent(task(), []) == "architect" and len(c.calls) == 2
    assert agent.calls_per_invoke == [2]

    c = Seq(["", "", "never reached"])
    assert ADKHarnessAgent(c, "m", max_tries=2)(task(), []) == "" and len(c.calls) == 2

    c = Seq(["", "architect"])
    assert ADKHarnessAgent(c, "m", max_tries=1)(task(), []) == "" and len(c.calls) == 1


def test_max_tries_must_be_positive():
    with pytest.raises(ValueError):
        ADKHarnessAgent(FakeClient("x"), "m", max_tries=0)


def test_state_does_not_leak_between_invocations():
    client = FakeClient("architect")
    agent = ADKHarnessAgent(client, "m")
    agent(task(), [{"content": "ROLE a | handles: Kelmar"}])
    agent(task(), [])
    second = client.calls[1]["messages"][0]["content"]
    assert "ROLE a" not in second and "(none)" in second


def test_the_gate_reaches_the_expected_verdicts_through_adk():
    bm = build_harness_benchmark(200, 200, 200, seed=1)
    cases = bm.reference_candidates()
    model = NotesModel(bm)
    agent = ADKHarnessAgent(model, "m")
    through_adk = make_harness_verifier(bm, agent=agent, method="bernstein").verify(
        [c.candidate for c in cases])
    offline = make_harness_verifier(bm, method="bernstein").verify([c.candidate for c in cases])
    for case, g, o in zip(cases, through_adk, offline):
        assert g.passed is case.should_pass, case.name
        assert (g.passed, g.mean_delta_u, g.ucb_f, g.ucb_r) == \
               (o.passed, o.mean_delta_u, o.ucb_f, o.ucb_r), case.name
    assert agent.calls_per_invoke and set(agent.calls_per_invoke) == {1}


def test_the_runner_flag_gives_the_same_dry_run_through_adk(capsys):
    import run_harness_llm
    outs = []
    for harness in ("direct", "adk"):
        assert run_harness_llm.main(["--dry-run", "--n", "40", "--harness", harness]) == 0
        outs.append(capsys.readouterr().out)
    assert outs[0] == outs[1] and "dry run: 600 calls" in outs[0]


def test_the_runner_builds_an_adk_agent_with_the_chosen_model_and_token_cap():
    import argparse
    import run_harness_llm
    args = argparse.Namespace(harness="adk", model="some-model", max_tokens=512)
    agent = run_harness_llm.make_agent(args, FakeClient("architect"))
    assert isinstance(agent, ADKHarnessAgent)
    assert agent.agent.model.model == "some-model" and agent.agent.model.max_tokens == 512
