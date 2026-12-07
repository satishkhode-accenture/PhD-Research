from framework.experience_collector import Experience, ExperienceCollector


def test_experience_metadata_defaults_to_empty_dict():
    a, b = Experience("t", "a", "o", 1.0), Experience("t", "a", "o", 1.0)
    assert a.metadata == {} and a.metadata is not b.metadata


def test_collect_buffers_and_returns_experience():
    c = ExperienceCollector()
    e = c.collect("t", "a", "o", 0.5, source="unit")
    assert e.metadata == {"source": "unit"}
    assert c.size == 1 and c.peek() == [e]


def test_peek_does_not_drain_and_returns_copy():
    c = ExperienceCollector()
    c.collect("t", "a", "o", 0.5)
    c.peek().clear()
    assert c.size == 1


def test_flush_drains_buffer():
    c = ExperienceCollector()
    c.collect("t1", "a", "o", 0.1)
    c.collect("t2", "a", "o", 0.2)
    batch = c.flush()
    assert [e.task for e in batch] == ["t1", "t2"]
    assert c.size == 0 and c.flush() == []


def test_hooks_called_per_experience_in_order():
    c = ExperienceCollector()
    seen = []
    c.add_hook(lambda e: seen.append(("h1", e.task)))
    c.add_hook(lambda e: seen.append(("h2", e.task)))
    c.collect("t", "a", "o", 0.0)
    assert seen == [("h1", "t"), ("h2", "t")]
