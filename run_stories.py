"""Verify story-driven development (dev -> QA -> rework loop) with the A/B gate.

    python run_stories.py                       # reference candidates and their verdicts
    python run_stories.py --evolve --seeds 20   # a labelled evolution loop, many seeds

Synthetic and offline (framework/story_loop.py). The dev and QA are deterministic
simulations, so this tests the plumbing and the verifier on stories, not any model's code.
"""
import sys

import run_docs
from framework.story_loop import build_story_benchmark


def main(argv=None) -> int:
    return run_docs.main(argv, build=build_story_benchmark, label="stories done",
                         doc=__doc__)


if __name__ == "__main__":
    sys.exit(main())
