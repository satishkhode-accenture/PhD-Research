"""Human review of skills waiting in a capability store.

A skill changes how the agent acts, so the evolution gate stores accepted skills
as PENDING; the agent cannot use one until a named person approves it here.

    python review_skills.py --db runs/evo.db list
    python review_skills.py --db runs/evo.db show 7
    python review_skills.py --db runs/evo.db approve 7 --reviewer dana --note "checked"
    python review_skills.py --db runs/evo.db reject 7 --reviewer dana --note "too broad"
    python review_skills.py --db runs/evo.db review --reviewer dana     # one by one

approve / reject refuse if the skill changed after you listed it (--version).

    python review_skills.py --db runs/evo.db verify          # approvals that do not check out
    python review_skills.py --db runs/evo.db reviewers add dana eli
    python review_skills.py --db runs/evo.db approve 7 --reviewer dana --recheck

Signing: with a key (--key-file, or env CAPSTORE_APPROVAL_KEY) every approval is
HMAC-signed and a skill whose signature does not verify is not usable, so editing
the database file by hand cannot approve a skill. `reviewers` sets an allow-list.
--recheck measures the skill again against the store's usable capabilities and
approves only if it passes. It uses the SYNTHETIC benchmark (--seed, --n), so it
is meaningful only for stores built by this repo's experiments.
"""
import argparse
import os
import sys

from framework.approval import RecheckFailed, approve_with_recheck
from framework.approval_queue import describe as describe_overlap, queue_report
from framework.benchmark import build_benchmark, make_ab_verifier, store_baseline
from framework.capability_store import (CapabilityStore, RecheckRequired, ReviewerNotAllowed,
                                        StaleReview)


def _describe(cap, full=False, overlap=None):
    m = cap["metadata"]
    evidence = " ".join(f"{k}={m[k]:.3f}" for k in ("lcb_delta_u", "ucb_f", "ucb_r", "ucb_c")
                        if isinstance(m.get(k), (int, float)))
    text = cap["content"] if full else cap["content"].replace("\n", " ")[:100]
    lines = [f"[{cap['id']}] v{cap['version']}  {m.get('approval_status', 'n/a')}  "
             f"{m.get('summary', '')}",
             f"     evidence: {evidence or 'none recorded'}",
             f"     {'content:' if full else ''} {text}"]
    if overlap is not None:
        lines.append(f"     coverage: {describe_overlap(overlap)}")
    rc = m.get("recheck")
    if rc:
        lines.append(f"     recheck: {'PASS' if rc['passed'] else 'FAIL'} (v{rc['version']})"
                     + ("" if rc["passed"] else f" - {rc['reason']}"))
    for h in m.get("approval_history", []):
        lines.append(f"     history: {h['action']} by {h['reviewer']} (v{h['version']})"
                     + (f" - {h['note']}" if h.get("note") else ""))
    return "\n".join(lines)


def _decide(store, cid, approve, reviewer, note, version, recheck=None):
    if approve and recheck is not None:
        bm = build_benchmark(recheck["n"], recheck["n"], recheck["n"], seed=recheck["seed"])
        ab = make_ab_verifier(bm, method="bernstein", baseline_caps=store_baseline(store))
        if version is not None and store.get_capability(cid)["version"] != version:
            raise StaleReview(f"skill {cid} changed since version {version}")
        approve_with_recheck(store, cid, reviewer, ab, note)
        print(f"re-check passed; approved skill {cid} by {reviewer.strip()}")
        return
    cap = store.review_capability(cid, approve, reviewer, note, expected_version=version)
    print(f"{'approved' if approve else 'rejected'} skill {cid} (v{cap['version']}) "
          f"by {reviewer.strip()}")


def main(argv=None, input_fn=input) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="capability store (SQLite file)")
    ap.add_argument("--key-file", default=None,
                    help="file holding the approval signing key (else env CAPSTORE_APPROVAL_KEY)")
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
        if name == "approve":
            sp.add_argument("--recheck", action="store_true",
                            help="re-measure on the synthetic benchmark; approve only if it passes")
            sp.add_argument("--seed", type=int, default=0)
            sp.add_argument("--n", type=int, default=300)
    sp = sub.add_parser("review", help="go through the pending skills interactively")
    sp.add_argument("--reviewer", required=True)
    sub.add_parser("verify", help="skills marked approved without a valid approval record")
    sp = sub.add_parser("reviewers", help="who may review (an allow-list)")
    sp.add_argument("action", choices=["list", "add", "remove", "clear"])
    sp.add_argument("names", nargs="*")
    a = ap.parse_args(argv)
    if a.db != ":memory:" and not os.path.exists(a.db):
        print(f"error: no such store: {a.db}", file=sys.stderr)
        return 2
    key = None
    if a.key_file:
        try:
            with open(a.key_file, "rb") as f:
                key = f.read().strip() or None
        except OSError as e:
            print(f"error: cannot read key file: {e}", file=sys.stderr)
            return 2
        if key is None:
            print("error: the key file is empty", file=sys.stderr)
            return 2
    try:
        with CapabilityStore(a.db, approval_key=key) as store:
            if a.cmd == "verify":
                bad = store.verify_approvals()
                print(f"{len(bad)} skill(s) approved without a valid approval record"
                      + (f": {bad}" if bad else ""))
                return 1 if bad else 0
            if a.cmd == "reviewers":
                cur = store.get_reviewers()
                if a.action == "list":
                    print("allow-list: " + (", ".join(cur) if cur is not None else "none (anyone with a name)"))
                elif a.action == "clear":
                    store.set_reviewers(None)
                    print("allow-list removed")
                else:
                    if not a.names:
                        raise ValueError("give at least one name")
                    names = set(cur or [])
                    names = names | set(a.names) if a.action == "add" else names - set(a.names)
                    store.set_reviewers(sorted(names))
                    print("allow-list: " + ", ".join(store.get_reviewers() or ["(empty: nobody may review)"]))
                return 0
            if a.cmd == "list":
                pending = store.get_pending_skills()
                print(f"{len(pending)} skill(s) pending")
                ov = {i.id: i for i in queue_report(store)}
                for c in sorted(pending, key=lambda c: c["id"]):
                    print(_describe(c, overlap=ov.get(c["id"])))
            elif a.cmd == "show":
                cap = store.get_capability(a.id)
                if cap is None or cap["store_type"] != "skill":
                    print(f"error: no skill with id {a.id}", file=sys.stderr)
                    return 2
                print(_describe(cap, full=True))
            elif a.cmd in ("approve", "reject"):
                rc = ({"seed": a.seed, "n": a.n} if a.cmd == "approve" and a.recheck else None)
                _decide(store, a.id, a.cmd == "approve", a.reviewer, a.note, a.version, rc)
            else:
                if not a.reviewer.strip():
                    raise ValueError("a review needs a named reviewer")
                for cap in sorted(store.get_pending_skills(), key=lambda c: c["id"]):
                    ov = {i.id: i for i in queue_report(store)}.get(cap["id"])
                    print(_describe(cap, full=True, overlap=ov))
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
    except (KeyError, ValueError, StaleReview, RecheckRequired, ReviewerNotAllowed,
            RecheckFailed) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
