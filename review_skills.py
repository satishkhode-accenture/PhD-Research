"""Human review of skills waiting in a capability store.

A skill changes how the agent acts, so the evolution gate stores accepted skills
as PENDING; the agent cannot use one until a named person approves it here.

    python review_skills.py --db runs/evo.db list
    python review_skills.py --db runs/evo.db show 7
    python review_skills.py --db runs/evo.db approve 7 --reviewer dana --note "checked"
    python review_skills.py --db runs/evo.db reject 7 --reviewer dana --note "too broad"
    python review_skills.py --db runs/evo.db review --reviewer dana     # one by one

approve / reject refuse if the skill changed after you listed it (--version).
"""
import argparse
import os
import sys

from framework.capability_store import CapabilityStore, StaleReview


def _describe(cap, full=False):
    m = cap["metadata"]
    evidence = " ".join(f"{k}={m[k]:.3f}" for k in ("lcb_delta_u", "ucb_f", "ucb_r", "ucb_c")
                        if isinstance(m.get(k), (int, float)))
    text = cap["content"] if full else cap["content"].replace("\n", " ")[:100]
    lines = [f"[{cap['id']}] v{cap['version']}  {m.get('approval_status', 'n/a')}  "
             f"{m.get('summary', '')}",
             f"     evidence: {evidence or 'none recorded'}",
             f"     {'content:' if full else ''} {text}"]
    for h in m.get("approval_history", []):
        lines.append(f"     history: {h['action']} by {h['reviewer']} (v{h['version']})"
                     + (f" - {h['note']}" if h.get("note") else ""))
    return "\n".join(lines)


def _decide(store, cid, approve, reviewer, note, version):
    cap = store.review_capability(cid, approve, reviewer, note, expected_version=version)
    print(f"{'approved' if approve else 'rejected'} skill {cid} (v{cap['version']}) "
          f"by {reviewer.strip()}")


def main(argv=None, input_fn=input) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="capability store (SQLite file)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="skills waiting for a decision")
    sp = sub.add_parser("show", help="one skill in full")
    sp.add_argument("id", type=int)
    for name in ("approve", "reject"):
        sp = sub.add_parser(name)
        sp.add_argument("id", type=int)
        sp.add_argument("--reviewer", required=True)
        sp.add_argument("--note", default="")
        sp.add_argument("--version", type=int, default=None,
                        help="version you reviewed; refuse if the skill has changed")
    sp = sub.add_parser("review", help="go through the pending skills interactively")
    sp.add_argument("--reviewer", required=True)
    a = ap.parse_args(argv)
    if a.db != ":memory:" and not os.path.exists(a.db):
        print(f"error: no such store: {a.db}", file=sys.stderr)
        return 2
    try:
        with CapabilityStore(a.db) as store:
            if a.cmd == "list":
                pending = store.get_pending_skills()
                print(f"{len(pending)} skill(s) pending")
                for c in sorted(pending, key=lambda c: c["id"]):
                    print(_describe(c))
            elif a.cmd == "show":
                cap = store.get_capability(a.id)
                if cap is None or cap["store_type"] != "skill":
                    print(f"error: no skill with id {a.id}", file=sys.stderr)
                    return 2
                print(_describe(cap, full=True))
            elif a.cmd in ("approve", "reject"):
                _decide(store, a.id, a.cmd == "approve", a.reviewer, a.note, a.version)
            else:
                if not a.reviewer.strip():
                    raise ValueError("a review needs a named reviewer")
                for cap in sorted(store.get_pending_skills(), key=lambda c: c["id"]):
                    print(_describe(cap, full=True))
                    while True:
                        ans = input_fn("approve / reject / skip / quit [a/r/s/q]? ").strip().lower()
                        if ans in ("a", "r", "s", "q"):
                            break
                    if ans == "q":
                        break
                    if ans == "s":
                        continue
                    note = input_fn("note (optional): ").strip()
                    _decide(store, cap["id"], ans == "a", a.reviewer, note, cap["version"])
    except (KeyError, ValueError, StaleReview) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
