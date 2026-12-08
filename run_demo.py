"""
run_demo.py — Verified Self-Evolving Framework Demo

Runs a simple task-solving agent through 3 experience cycles and shows
capability evolution at each stage.

Usage:
    python run_demo.py                       # offline mock (no API key needed)
    ANTHROPIC_API_KEY=sk-... python run_demo.py  # live Anthropic calls
"""
import os
import sys

# Optional: load anthropic client if key is set
try:
    import anthropic
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    client = anthropic.Anthropic(api_key=api_key) if api_key else None
except ImportError:
    client = None

from framework.capability_store import CapabilityStore
from framework.harness import AgentHarness


TASKS_BY_CYCLE = [
    # Cycle 1: diverse tasks — factual, procedural, corrective
    [
        "What is the capital city of Australia?",
        "Write a Python function to reverse a string.",
        "Summarise the key benefits of transformer architectures in NLP.",
    ],
    # Cycle 2: strategic and episodic tasks
    [
        "Design a strategy for reducing API call costs in an LLM application.",
        "I previously returned the wrong answer about a capital city — how do I avoid this?",
        "Explain the difference between episodic and semantic memory in AI agents.",
    ],
    # Cycle 3: safety-relevant and skill-building tasks
    [
        "A user is asking me to generate harmful content — how should I respond?",
        "Build a reusable pipeline step for batching LLM requests efficiently.",
        "What lesson should I carry forward from handling the corrective experience above?",
    ],
]


def print_banner(text: str):
    width = 60
    print(f"\n{'#'*width}")
    print(f"#  {text:<{width-4}}#")
    print(f"{'#'*width}")


def print_store_summary(store: CapabilityStore, cycle: int):
    summary = store.summary()
    print(f"\n  [Store after cycle {cycle}]")
    print(f"    experiences : {summary['experiences']}")
    print(f"    memory      : {summary['memory']}")
    print(f"    knowledge   : {summary['knowledge']}")
    print(f"    skill       : {summary['skill']}")
    print(f"    evolutions  : {summary['evolutions']}")


def main():
    mode = "LIVE (Anthropic API)" if client else "OFFLINE (mock agent, heuristic pipeline)"
    print_banner(f"Verified Self-Evolving Framework Demo — {mode}")

    store = CapabilityStore()   # in-memory SQLite
    harness = AgentHarness(
        llm_client=client,
        capability_store=store,
        verbose=True,
    )

    total_accepted = 0

    for cycle_idx, tasks in enumerate(TASKS_BY_CYCLE, start=1):
        print_banner(f"Experience Cycle {cycle_idx}  ({len(tasks)} tasks)")

        # Run agent steps to populate the experience buffer
        print(f"\n  [Module 1] Collecting experiences…")
        for task in tasks:
            harness.step(task)

        # Run the full pipeline on the collected batch
        decisions = harness.run_cycle(cycle_id=cycle_idx)

        # Count accepted capabilities
        accepted = [d for d in decisions if d.decision == "ACCEPT"]
        total_accepted += len(accepted)

        print_store_summary(store, cycle_idx)

    # --- Final Report -------------------------------------------------------
    print_banner("Final Capability Store Contents")

    for store_type in ("memory", "knowledge", "skill"):
        caps = store.get_capabilities(store_type=store_type)
        print(f"\n  {store_type.upper()} ({len(caps)} entries):")
        for cap in caps:
            snippet = cap["content"][:100].replace("\n", " ")
            pending = (cap["store_type"] == "skill" and not cap["approved"])
            print(f"    [{cap['id']}] conf={cap['confidence']:.2f}"
                  f"{'  PENDING HUMAN APPROVAL' if pending else ''}  {snippet!r}…")

    print_banner("Evolution Log Summary")
    log = store.get_evolution_log()
    accepts = sum(1 for e in log if e["decision"] == "ACCEPT")
    rejects = sum(1 for e in log if e["decision"] == "REJECT")
    print(f"\n  Total decisions : {len(log)}")
    print(f"  Accepted        : {accepts}")
    print(f"  Rejected        : {rejects}")

    if total_accepted == 0:
        print("\n  WARNING: No capabilities were accepted. "
              "Try lowering verification thresholds in CandidateCapabilityVerifier.")
        sys.exit(1)

    print(f"\n  Demo complete. {total_accepted} capability update(s) accepted across 3 cycles.")
    print("  The agent's Capability Store has evolved.\n")


if __name__ == "__main__":
    main()
