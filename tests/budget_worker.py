"""Worker for test_shared_budget_processes: spend N alpha tests on a shared store."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from framework.alpha_spending import AlphaSpender          # noqa: E402
from framework.capability_store import CapabilityStore     # noqa: E402


def main(db, go_file, out_file, n, naive="0"):
    with CapabilityStore(db) as st:
        sp = AlphaSpender(0.10, "geometric", rate=0.95, store=st)
        while not os.path.exists(go_file):                  # start together
            time.sleep(0.001)
        levels = []
        for _ in range(int(n)):
            if naive == "1":                                # the old, non-atomic way
                state = st.get_meta(sp.key)
                time.sleep(0.002)                           # widen the race: on a fast
                                                            # runner it may never occur
                st.set_meta(sp.key, {**state, "tests": state["tests"] + 1})
                levels.append(sp.alpha_at(state["tests"] + 1))
            else:
                levels.append(sp.next_alpha())
    with open(out_file, "w") as f:
        json.dump(levels, f)


if __name__ == "__main__":
    main(*sys.argv[1:])
