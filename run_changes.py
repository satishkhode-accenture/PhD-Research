"""Verify change management (a requirement changes after the work started) with the A/B gate.

    python run_changes.py                       # reference candidates and their verdicts
    python run_changes.py --evolve --seeds 20   # a labelled evolution loop, many seeds

Synthetic and offline (framework/change_management.py). The change manager is a
simulation, so this tests the plumbing and the verifier on changes, not any model.
"""
import sys

import run_docs
from framework.change_management import build_change_benchmark


def main(argv=None) -> int:
    return run_docs.main(argv, build=build_change_benchmark, label="changes handled",
                         doc=__doc__)


if __name__ == "__main__":
    sys.exit(main())
