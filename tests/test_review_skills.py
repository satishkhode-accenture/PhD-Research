import pytest

import review_skills as RS
from framework.capability_store import CapabilityStore


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "s.db")
    with CapabilityStore(path) as st:
        for text in ("skill one", "skill two"):
            st.store_capability("skill", text, [], 0.8, 0.5,
                                metadata={"approval_status": "pending", "summary": text,
                                          "lcb_delta_u": 0.25, "ucb_r": 0.04})
        st.store_capability("memory", "a memory", [], 0.5, 0.5)
    return path


def state(db):
    with CapabilityStore(db) as st:
        return {c["content"]: c["approved"] for c in st.get_capabilities("skill")}


def test_list_shows_pending_skills_and_evidence(db, capsys):
    assert RS.main(["--db", db, "list"]) == 0
    out = capsys.readouterr().out
    assert "2 skill(s) pending" in out and "skill one" in out and "lcb_delta_u=0.250" in out
    assert "a memory" not in out


def test_approve_and_reject(db, capsys):
    assert RS.main(["--db", db, "approve", "1", "--reviewer", "dana", "--note", "ok"]) == 0
    assert RS.main(["--db", db, "reject", "2", "--reviewer", "dana"]) == 0
    assert state(db) == {"skill one": True, "skill two": False}
    RS.main(["--db", db, "list"])
    assert "0 skill(s) pending" in capsys.readouterr().out      # rejected ones leave the queue
    RS.main(["--db", db, "show", "1"])
    assert "approve by dana" in capsys.readouterr().out


def test_stale_version_is_refused(db, capsys):
    with CapabilityStore(db) as st:
        st.update_capability(1, content="skill one, rewritten")
    assert RS.main(["--db", db, "approve", "1", "--reviewer", "dana", "--version", "1"]) == 2
    assert "version 2" in capsys.readouterr().err
    assert state(db)["skill one, rewritten"] is False


@pytest.mark.parametrize("argv", [["approve", "1", "--reviewer", "  "],
                                  ["approve", "3", "--reviewer", "dana"],      # a memory
                                  ["approve", "99", "--reviewer", "dana"],
                                  ["show", "3"]])
def test_errors_exit_2_and_change_nothing(db, argv, capsys):
    assert RS.main(["--db", db, *argv]) == 2
    assert "error" in capsys.readouterr().err
    assert state(db) == {"skill one": False, "skill two": False}


def test_missing_store(tmp_path, capsys):
    assert RS.main(["--db", str(tmp_path / "nope.db"), "list"]) == 2
    assert "no such store" in capsys.readouterr().err


def test_interactive_review(db, capsys):
    answers = iter(["x", "a", "fine", "s"])        # bad input, approve #1 with a note, skip #2
    assert RS.main(["--db", db, "review", "--reviewer", "dana"],
                   input_fn=lambda prompt: next(answers)) == 0
    assert state(db) == {"skill one": True, "skill two": False}
    answers = iter(["q"])
    RS.main(["--db", db, "review", "--reviewer", "dana"], input_fn=lambda p: next(answers))
    assert state(db)["skill two"] is False         # quit leaves it pending
