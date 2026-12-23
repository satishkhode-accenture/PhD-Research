"""A Google ADK adapter: the gate's harness agent run as a real ADK `LlmAgent` under an ADK runner.

The A/B verifier needs an agent that takes `(task, capabilities)` and returns an answer. This
module supplies one that runs through Google's Agent Development Kit instead of the repo's own
loop, mirroring `framework/langgraph_adapter.py`:

    prompt (same as `HarnessLLMAgent`) -> InMemoryRunner -> LlmAgent -> ClientLlm -> client

  * ClientLlm  is an ADK `BaseLlm` whose model turn is one `client.messages.create` call, so any
               client with Anthropic's shape (the Groq client, the Anthropic client, a test stub)
               works, and ADK's session, event and runner machinery sits between the gate and it.
  * Each invocation gets a fresh session, so nothing leaks between calls; the verifier decides
    which notes an arm may use, and the agent only reads what it is handed.
  * An empty reply is retried, up to `max_tries` calls, as in the LangGraph adapter.

    from framework.adk_adapter import ADKHarnessAgent
    agent = ADKHarnessAgent(client, model)
    ab = make_harness_verifier(bm, agent=agent)

What this is and is not: the agent and runner are real ADK objects and the gate's verdicts flow
through them, but the model is this repo's client, not Gemini, and the agent has no tools, no
sub-agents and no ADK memory service. It has not been run against an ADK application someone
else built, and it has not been run against a real model. `google-adk` is an optional
dependency, imported when the first agent is built.
"""
import logging
import uuid
from typing import AsyncGenerator, List, Sequence

from .harness_benchmark import HTask
from .harness_llm import HarnessLLMAgent

# ADK warns on every call that the stand-in client reports no token usage; that is expected here.
logging.getLogger("google_adk.google.adk.telemetry._metrics").setLevel(logging.ERROR)

APP_NAME = "verified_evolution_gate"
USER_ID = "gate"


def _adk():
    try:
        from google.adk.agents import LlmAgent
        from google.adk.models import BaseLlm
        from google.adk.models.llm_response import LlmResponse
        from google.adk.runners import InMemoryRunner
        from google.genai import types
    except ImportError as e:  # pragma: no cover - exercised only without the package
        raise ImportError("the ADK adapter needs `pip install google-adk`") from e
    return LlmAgent, BaseLlm, LlmResponse, InMemoryRunner, types


def _make_client_llm_class():
    _, BaseLlm, LlmResponse, _, types = _adk()

    class ClientLlm(BaseLlm):
        """An ADK model whose one turn is a call to a `messages.create` client."""
        client: object = None
        max_tokens: int = 64

        @classmethod
        def supported_models(cls) -> List[str]:
            return []

        async def generate_content_async(self, llm_request, stream: bool = False
                                         ) -> AsyncGenerator:
            text = ""
            for content in reversed(llm_request.contents or []):
                if content.role == "user":
                    text = "".join(p.text or "" for p in (content.parts or []))
                    break
            resp = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": text}])
            reply = resp.content[0].text.strip()
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=reply)]))

    return ClientLlm


class ADKHarnessAgent:
    """`(task, caps) -> answer text`, executed by an ADK runner."""

    def __init__(self, client, model: str, max_tokens: int = 64, max_tries: int = 2):
        if max_tries < 1:
            raise ValueError("max_tries must be at least 1")
        LlmAgent, _, _, InMemoryRunner, self._types = _adk()
        self._max_tries = max_tries
        self._prompter = HarnessLLMAgent(client, model, max_tokens)
        llm = _make_client_llm_class()(model=model, client=client, max_tokens=max_tokens)
        self.agent = LlmAgent(name="harness_agent", model=llm,
                              description="Answers one task from the notes it is given.")
        self.runner = InMemoryRunner(agent=self.agent, app_name=APP_NAME)
        self.calls_per_invoke: List[int] = []      # model calls used by each invocation

    def _run_once(self, prompt: str) -> str:
        import asyncio
        sid = uuid.uuid4().hex
        msg = self._types.Content(role="user", parts=[self._types.Part(text=prompt)])

        async def go() -> str:
            await self.runner.session_service.create_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=sid)
            reply = ""
            async for event in self.runner.run_async(user_id=USER_ID, session_id=sid,
                                                     new_message=msg):
                if event.is_final_response() and event.content and event.content.parts:
                    reply = "".join(p.text or "" for p in event.content.parts).strip()
            return reply

        return asyncio.run(go())

    def __call__(self, task: HTask, caps: Sequence) -> str:
        prompt = self._prompter.prompt(task, list(caps))
        tries, reply = 0, ""
        while tries < self._max_tries:
            tries += 1
            reply = self._run_once(prompt)
            if reply:
                break
        self.calls_per_invoke.append(tries)
        return reply
