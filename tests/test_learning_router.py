import pytest

from framework.experience_collector import Experience
from framework.experience_utility_estimator import UTILITY_CLASSES, UtilityEstimate
from framework.learning_router import MIN_UTILITY, ROUTING_TABLE, LearningRouter


def est(cls, score=0.8):
    return UtilityEstimate(Experience("t", "a", "o", 0.5), cls, score, "r")


def route_one(cls, score=0.8, **kw):
    return LearningRouter(**kw).route([est(cls, score)])[0]


def test_routing_table_covers_all_classes():
    assert set(ROUTING_TABLE) == set(UTILITY_CLASSES)


@pytest.mark.parametrize("cls,dests", [
    ("factual", ["knowledge"]), ("episodic", ["memory"]),
    ("corrective", ["memory"]), ("strategic", ["knowledge"]),
    ("procedural", ["skill"]), ("safety-relevant", ["memory", "knowledge"]),
])
def test_class_routes_to_destinations(cls, dests):
    d = route_one(cls)
    assert d.routed and d.destinations == dests


def test_redundant_dropped_even_with_high_score():
    d = route_one("redundant", 0.99)
    assert not d.routed and d.destinations == [] and "drop" in d.reason


def test_below_threshold_not_routed_and_boundary_inclusive():
    assert not route_one("factual", MIN_UTILITY - 0.01).routed
    assert route_one("factual", MIN_UTILITY).routed


def test_custom_threshold():
    assert not route_one("factual", 0.5, min_utility=0.6).routed
    assert route_one("factual", 0.5, min_utility=0.4).routed


def test_unknown_class_defaults_to_memory():
    assert route_one("mystery").destinations == ["memory"]


def test_one_decision_per_estimate_in_order():
    es = [est("factual"), est("redundant"), est("procedural")]
    ds = LearningRouter().route(es)
    assert [d.estimate for d in ds] == es
