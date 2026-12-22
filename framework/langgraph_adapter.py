"""A LangGraph adapter: the gate's harness agent run as a compiled LangGraph graph.

The A/B verifier needs an agent that takes `(task, capabilities)` and returns an answer. This
module supplies one whose control flow is a real LangGraph `StateGraph`, so the gate can be run
against a third-party agent runtime instead of the repo's own loop:

    START -> select_notes -> compose -> act -> check --(empty reply, tries left)--> act
                                                  \\--(otherwise)--> finish -> END

  * select_notes  takes the capability notes for this call. The verifier decides which notes an
                  arm may use (baseline, or baseline plus the candidate); the graph only reads
                  what it is handed.
  * compose       builds the prompt (the same prompt as `HarnessLLMAgent`).
  * act           calls the model through any client with Anthropic's `messages.create` shape.
  * check         a conditional edge: an empty reply is retried, up to `max_tries` calls.
  * finish        strips the reply.

`approved_capabilities_node(store)` is the other direction: a node an existing LangGraph app can
add so its agent reads only capabilities the store allows it to use (approved, not pending).

    from framework.langgraph_adapter import LangGraphHarnessAgent
    agent = LangGraphHarnessAgent(client, model)
    ab = make_harness_verifier(bm, agent=agent)

What this is and is not: the graph is real and the gate's verdicts flow through it, but the nodes
are plain functions that call this repo's model client. It does not use LangChain models, tools,
memory or LangGraph's checkpointer, and it has not been run against an application someone
else built. `langgraph` is an optional dependency, imported when the first agent is built.
"""
from typing import Any, Callable, Dict, List, Optional, Sequence, TypedDict

from .harness_benchmark import HTask
from .harness_llm import HarnessLLMAgent


class AgentState(TypedDict, total=False):
    task: HTask
    caps: List[Dict]
    notes: List[Dict]
    prompt: str
    reply: str
    tries: int
    answer: str


def _langgraph():
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as e:  # pragma: no cover - exercised only without the package
        raise ImportError("the LangGraph adapter needs `pip install langgraph`") from e
    return StateGraph, START, END


class LangGraphHarnessAgent:
    """`(task, caps) -> answer text`, executed as a LangGraph graph."""

    def __init__(self, client, model: str, max_tokens: int = 64, max_tries: int = 2):
        if max_tries < 1:
            raise ValueError("max_tries must be at least 1")
        self._client, self._model, self._max_tokens = client, model, max_tokens
        self._max_tries = max_tries
        self._prompter = HarnessLLMAgent(client, model, max_tokens)
        self.calls_per_invoke: List[int] = []      # model calls used by each invocation
        self.graph = self._build()

    # -- nodes ---------------------------------------------------------------------------
    def _select_notes(self, state: AgentState) -> Dict[str, Any]:
        return {"notes": list(state.get("caps") or []), "tries": 0}

    def _compose(self, state: AgentState) -> Dict[str, Any]:
        return {"prompt": self._prompter.prompt(state["task"], state["notes"])}

    def _act(self, state: AgentState) -> Dict[str, Any]:
        resp = self._client.messages.create(
            model=self._model, max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": state["prompt"]}])
        return {"reply": resp.content[0].text.strip(), "tries": state.get("tries", 0) + 1}

    def _route_after_act(self, state: AgentState) -> str:
        if not state.get("reply") and state.get("tries", 0) < self._max_tries:
            return "act"
        return "finish"

    @staticmethod
    def _finish(state: AgentState) -> Dict[str, Any]:
        return {"answer": (state.get("reply") or "").strip()}

    def _build(self):
        StateGraph, START, END = _langgraph()
        g = StateGraph(AgentState)
        g.add_node("select_notes", self._select_notes)
        g.add_node("compose", self._compose)
        g.add_node("act", self._act)
        g.add_node("finish", self._finish)
        g.add_edge(START, "select_notes")
        g.add_edge("select_notes", "compose")
        g.add_edge("compose", "act")
        g.add_conditional_edges("act", self._route_after_act, {"act": "act", "finish": "finish"})
        g.add_edge("finish", END)
        return g.compile()

    # -- the gate's agent interface ------------------------------------------------------
    def __call__(self, task: HTask, caps: Sequence[Dict]) -> str:
        out = self.graph.invoke({"task": task, "caps": list(caps)})
        self.calls_per_invoke.append(out.get("tries", 0))
        return out["answer"]


def approved_capabilities_node(store, store_type: Optional[str] = None) -> Callable[[dict], dict]:
    """A LangGraph node that puts the store's usable capabilities in the state as `caps`.

    It reads `get_active_capabilities()`, so a skill that is still pending a human decision is
    never handed to the agent. Add it as the first node of an existing graph:
    `graph.add_node("capabilities", approved_capabilities_node(store))`.
    """
    def node(state: dict) -> dict:
        return {"caps": store.get_active_capabilities(store_type)}
    return node
