import pytest

from framework.distillation import ExperienceToCapabilityDistiller
from framework.experience_collector import Experience
from framework.experience_utility_estimator import UtilityEstimate
from framework.learning_router import RoutingDecision
from .fakes import FakeClient


def dec(dests, outcome="out", cls="factual", score=0.8, reward=0.6, routed=True):
    e = UtilityEstimate(Experience("t", "a", outcome, reward), cls, score, "r")
    return RoutingDecision(e, dests, routed, "r")


def test_empty_and_unrouted_produce_no_candidates():
    d = ExperienceToCapabilityDistiller()
    assert d.distill([], {}) == []
    assert d.distill([dec([], routed=False)], {}) == []


def test_groups_by_destination_one_candidate_each():
    ds = [dec(["memory"]), dec(["knowledge"]), dec(["memory", "knowledge"])]
    cands = ExperienceToCapabilityDistiller().distill(ds, {})
    by = {c.destination: c for c in cands}
    assert set(by) == {"memory", "knowledge"} and len(cands) == 2
    assert by["memory"].metadata["n_experiences"] == 2
    assert by["knowledge"].metadata["n_experiences"] == 2


def test_heuristic_content_scores_and_ids():
    a, b = dec(["memory"], "first", "episodic", 0.4, 0.2), dec(["memory"], "second", "corrective", 0.8, 0.6)
    c = ExperienceToCapabilityDistiller().distill([a, b], {id(a): 11, id(b): 22})[0]
    assert c.content == "[episodic] first | [corrective] second"
    assert c.utility_score == pytest.approx(0.6)
    assert c.confidence == pytest.approx(0.6 * 0.9 + 0.4 * 0.1)
    assert c.source_experience_ids == [11, 22]
    assert c.metadata["avg_reward"] == pytest.approx(0.4)


def test_heuristic_ids_skip_unmapped_decisions():
    a, b = dec(["memory"]), dec(["memory"])
    c = ExperienceToCapabilityDistiller().distill([a, b], {id(b): 5})[0]
    assert c.source_experience_ids == [5]


def test_heuristic_skill_content_is_numbered_procedure():
    c = ExperienceToCapabilityDistiller().distill([dec(["skill"], "do x", "procedural")], {})[0]
    assert c.content.startswith("Procedure derived from 1 experience(s):\n1. ")


def test_confidence_capped_at_one():
    c = ExperienceToCapabilityDistiller().distill([dec(["memory"], score=1.0, reward=1.0)], {})[0]
    assert c.confidence <= 1.0


def test_llm_distill_parses_response():
    client = FakeClient('{"content": "insight", "confidence": 0.9, "utility_score": 0.7, "summary": "s"}')
    d = dec(["knowledge"])
    c = ExperienceToCapabilityDistiller(client, model="m").distill([d], {id(d): 3})[0]
    assert (c.content, c.confidence, c.utility_score, c.summary) == ("insight", 0.9, 0.7, "s")
    assert c.source_experience_ids == [3]
    assert c.metadata == {"model": "m", "n_experiences": 1}
    assert "knowledge" in client.calls[0]["messages"][0]["content"]


def test_llm_defaults_for_missing_fields():
    c = ExperienceToCapabilityDistiller(FakeClient("{}")).distill([dec(["memory"])], {})[0]
    assert (c.content, c.confidence, c.utility_score) == ("No content extracted", 0.6, 0.6)


@pytest.mark.parametrize("reply", ["no json", "{bad}", RuntimeError("x")])
def test_llm_failure_falls_back_to_heuristic(reply):
    c = ExperienceToCapabilityDistiller(FakeClient(reply)).distill([dec(["memory"], "out")], {})[0]
    assert c.content == "[factual] out"
    assert c.summary.startswith("Heuristic")


@pytest.mark.parametrize("reply,expect", [
    ("no json", "no JSON"),
    ("{bad}", "JSONDecodeError"),
    (RuntimeError("api down"), "api down"),
])
def test_llm_fallback_is_logged_and_counted(reply, expect, caplog):
    d = ExperienceToCapabilityDistiller(FakeClient(reply))
    with caplog.at_level("WARNING", logger="framework.distillation"):
        d.distill([dec(["memory"]), dec(["knowledge"])], {})
    assert d.fallback_count == 2
    assert len(caplog.records) == 2 and expect in caplog.text
    assert "'memory'" in caplog.text and "'knowledge'" in caplog.text


def test_successful_llm_call_logs_nothing(caplog):
    d = ExperienceToCapabilityDistiller(FakeClient('{"content": "x"}'))
    with caplog.at_level("WARNING"):
        d.distill([dec(["memory"])], {})
    assert d.fallback_count == 0 and caplog.records == []
