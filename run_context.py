"""Verify project-level context (standards every role reads) with the A/B gate.

    python run_context.py                       # reference candidates and their verdicts
    python run_context.py --evolve --seeds 20   # a labelled evolution loop, many seeds

The story benchmark with project standards (framework/story_loop.py, standards=True): a story
is done only if the dev worked to exactly the product's standards, which it can only know
from a CONTEXT artifact. Synthetic and offline; the dev is a simulation.
"""
import sys
from functools import partial

import run_docs
from framework.story_loop import build_story_benchmark


def main(argv=None) -> int:
    return run_docs.main(argv, build=partial(build_story_benchmark, standards=True),
                         label="stories done", doc=__doc__)


if __name__ == "__main__":
    sys.exit(main())
