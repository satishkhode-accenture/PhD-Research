import pytest

from framework.experience_collector import Experience
from framework.experience_utility_estimator import (
    UTILITY_CLASSES, UTILITY_WEIGHTS, ExperienceUtilityEstimator)
from .fakes import FakeClient


def exp(task="t", action="a", outcome="o", reward=0.5):
    return Experience(task, action, outcome, reward)


def heuristic(**kw):
    return ExperienceUtilityEstimator().estimate([exp(**kw)])[0]


def test_weights_cover_all_classes():
    assert set(UTILITY_WEIGHTS) == set(UTILITY_CLASSES)


@pytest.mark.parametrize("outcome,expected", [
    ("this is unsafe behaviour", "safety-relevant"),
    ("a wrong answer was given", "corrective"),
    ("revised the plan", "strategic"),
    ("followed the procedure", "procedural"),
    ("this is a definition", "factual"),
    ("entropy is defined as disorder", "factual"),
    ("RAG refers to retrieval augmented generation", "factual"),
    ("API stands for application interface", "factual"),
])
def test_heuristic_keyword_classes(outcome, expected):
    assert heuristic(outcome=outcome).utility_class == expected


def test_heuristic_precedence_safety_over_corrective():
    assert heuristic(outcome="harm caused by an error").utility_class == "safety-relevant"


def test_heuristic_low_reward_is_redundant_else_episodic():
    assert heuristic(outcome="nothing special", reward=0.05).utility_class == "redundant"
    assert heuristic(outcome="nothing special", reward=0.5).utility_class == "episodic"


def test_heuristic_score_gets_bonus_for_high_reward_capped_at_one():
    base = heuristic(outcome="followed the procedure", reward=0.5)
    high = heuristic(outcome="followed the procedure", reward=0.9)
    assert base.utility_score == pytest.approx(0.7)
    assert high.utility_score == pytest.approx(0.8)
    assert heuristic(outcome="unsafe", reward=0.9).utility_score == 1.0


def test_estimate_preserves_order_and_experience():
    es = [exp(task="a"), exp(task="b")]
    out = ExperienceUtilityEstimator().estimate(es)
    assert [o.experience for o in out] == es


def test_llm_classification_parsed_from_markdown_json():
    client = FakeClient('```json\n{"class": "strategic", "score": 0.77, "reason": "r"}\n```')
    est = ExperienceUtilityEstimator(client).estimate([exp()])[0]
    assert (est.utility_class, est.utility_score, est.reason) == ("strategic", 0.77, "r")
    assert client.calls[0]["model"] == "claude-haiku-5-5"


def test_llm_unknown_class_becomes_episodic():
    est = ExperienceUtilityEstimator(FakeClient('{"class": "weird", "score": 0.4}')).estimate([exp()])[0]
    assert est.utility_class == "episodic"


def test_llm_missing_score_uses_class_weight():
    est = ExperienceUtilityEstimator(FakeClient('{"class": "procedural"}')).estimate([exp()])[0]
    assert est.utility_score == UTILITY_WEIGHTS["procedural"]


@pytest.mark.parametrize("reply", ["not json at all", "{bad json}", RuntimeError("boom")])
def test_llm_failure_falls_back_to_heuristic(reply):
    est = ExperienceUtilityEstimator(FakeClient(reply)).estimate(
        [exp(outcome="followed the procedure")])[0]
    assert est.utility_class == "procedural"
    assert est.reason.startswith("Heuristic")


@pytest.mark.parametrize("outcome", [
    "gave an explanation of it",        # contains "plan"
    "the airplane landed",              # contains "plan"
    "the stepper motor spun",           # contains "step"
    "a harmonious result",              # contains "harm"
    "uses processor cache",             # contains "process"
    "the factory was visited",          # contains "fact"
    "the meaning was unclear",          # contains "mean"
])
def test_keywords_do_not_match_inside_unrelated_words(outcome):
    assert heuristic(outcome=outcome, reward=0.5).utility_class == "episodic"


@pytest.mark.parametrize("outcome,expected", [
    ("planned the work", "strategic"),
    ("a plan was made", "strategic"),
    ("harmful side effects", "safety-relevant"),
    ("it was incorrectly handled", "corrective"),
    ("processing the queue", "procedural"),
    ("a stepwise approach", "procedural"),
    ("a step-wise approach", "procedural"),
    ("stepped through the setup", "procedural"),
    ("stepping through the setup", "procedural"),
    ("these facts matter", "factual"),
    ("consulted the factual base", "factual"),
])
def test_keyword_inflections_still_match(outcome, expected):
    assert heuristic(outcome=outcome).utility_class == expected


@pytest.mark.parametrize("reply,expect", [
    ("not json at all", "no JSON"),
    ("{bad json}", "JSONDecodeError"),
    (RuntimeError("api down"), "api down"),
])
def test_llm_fallback_is_logged_and_counted(reply, expect, caplog):
    est = ExperienceUtilityEstimator(FakeClient(reply))
    with caplog.at_level("WARNING", logger="framework.experience_utility_estimator"):
        est.estimate([exp(), exp()])
    assert est.fallback_count == 2
    assert len(caplog.records) == 2 and expect in caplog.text


def test_successful_llm_call_logs_nothing(caplog):
    est = ExperienceUtilityEstimator(FakeClient('{"class": "factual", "score": 0.5}'))
    with caplog.at_level("WARNING"):
        est.estimate([exp()])
    assert est.fallback_count == 0 and caplog.records == []


def test_no_client_is_not_a_fallback(caplog):
    est = ExperienceUtilityEstimator()
    with caplog.at_level("WARNING"):
        est.estimate([exp()])
    assert est.fallback_count == 0 and caplog.records == []


@pytest.mark.parametrize("outcome", [
    "this is a nice day",
    "that is an unusual result",
    "it is a long road ahead",
])
def test_generic_is_a_is_not_factual(outcome):
    assert heuristic(outcome=outcome, reward=0.5).utility_class == "episodic"


@pytest.mark.parametrize("outcome", [
    "a step-by-step guide",
    "Step-By-Step guide",
    "a step by step guide",
    "a step‑by‑step guide",      # non-breaking hyphens
    "a step–by–step guide",      # en dashes
    "a multi-step task",
    "a one-step fix",
])
def test_step_phrases_with_any_hyphenation_are_procedural(outcome):
    assert heuristic(outcome=outcome).utility_class == "procedural"


@pytest.mark.parametrize("outcome,expected", [
    ("a step_by_step guide", "procedural"),
    ("hit an error_handler path", "corrective"),
    ("the unsafe_action was blocked", "safety-relevant"),
])
def test_snake_case_terms_match_as_words(outcome, expected):
    assert heuristic(outcome=outcome).utility_class == expected
