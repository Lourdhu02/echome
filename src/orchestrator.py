"""ECHOME orchestrator: LLM-driven intent routing over LangGraph.

The classifier asks a local LLM (Ollama) to label each user turn as a
``system_task`` or ``conversation`` and routes to the matching specialist
agent. When Ollama is unreachable the orchestrator degrades to deterministic
keyword rules, so the graph never hard-fails on a missing model.

Before classification, relevant context is retrieved from the
:class:`~src.memory_manager.MemoryManager` (episodic hits re-ranked by
similarity x recency, plus semantic facts and procedural patterns) and handed
to both the executing agent and the episodic store after the turn completes.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph

from src.agents.specialist_agents import AGENT_REGISTRY, SpecialistAgent
from src.llm import LLMError
from src.memory_manager import MemoryManager

logger = logging.getLogger(__name__)

#: Labels the classifier may emit. Kept deliberately small for reliability.
INTENT_LABELS = ("system_task", "conversation")

#: Agent routed to for each intent label.
INTENT_AGENT_MAP: Dict[str, str] = {
    "system_task": "bash",
    "conversation": "tech",
}

_INTENT_SYSTEM_PROMPT = (
    "You are the intent classifier of an agent system. "
    "Classify the user message into exactly one of these labels:\n"
    "- system_task: the user wants a command run or files inspected on the "
    "machine (list files, show contents, search text).\n"
    "- conversation: anything else (questions, chat, explanations).\n"
    "Reply with the label only."
)

_KEYWORD_TRIGGERS = ("run ", "ls", "pwd", "grep", "mkdir", "cat ")


class AgentState(TypedDict):
    """The state of the ECHOME orchestrator graph."""

    messages: List[BaseMessage]
    session_id: Optional[str]
    intent: str
    next_agent: str
    memories: Dict[str, Any]
    results: Dict[str, Any]


class Orchestrator:
    """Routes user input to specialist agents via an LLM classifier.

    Args:
        memory_manager: Optional memory system; when absent the orchestrator
            still routes and executes but stores/retrieves nothing.
        llm: Optional local LLM client (e.g. ``OllamaLLM``); when absent or
            unreachable, keyword-based classification is used instead.
        agents: Agent registry override; defaults to
            :data:`src.agents.specialist_agents.AGENT_REGISTRY`.
    """

    def __init__(
        self,
        memory_manager: Optional[MemoryManager] = None,
        llm: Optional[Any] = None,
        agents: Optional[Dict[str, SpecialistAgent]] = None,
    ):
        self.memory_manager = memory_manager
        self.llm = llm
        self.agents: Dict[str, SpecialistAgent] = (
            agents if agents is not None else dict(AGENT_REGISTRY)
        )
        self.workflow = StateGraph(AgentState)
        self._build_graph()

    # ------------------------------------------------------------------ #
    # Classification
    # ------------------------------------------------------------------ #

    @staticmethod
    def _keyword_classify(message_lower: str) -> str:
        """Deterministic fallback classifier used when no LLM is available."""
        if any(trigger in message_lower for trigger in _KEYWORD_TRIGGERS):
            return "system_task"
        return "conversation"

    def _classify_intent(self, state: AgentState) -> Dict[str, Any]:
        """Retrieves memories, then classifies intent (LLM with fallback)."""
        last_message = str(state["messages"][-1].content)
        lowered = last_message.lower()

        memories: Dict[str, Any] = {
            "episodic": [],
            "semantic": {},
            "procedural": [],
        }
        if self.memory_manager is not None:
            memories = self.memory_manager.retrieve_relevant(last_message)

        intent = ""
        if self.llm is not None:
            try:
                reply = self.llm.generate(
                    f"User message: {last_message}\n\nLabel:",
                    system=_INTENT_SYSTEM_PROMPT,
                    temperature=0.0,
                ).lower()
                for label in INTENT_LABELS:
                    if label in reply:
                        intent = label
                        break
            except LLMError as exc:
                logger.warning("LLM classification unavailable (%s); using keywords.", exc)
        if not intent:
            intent = self._keyword_classify(lowered)

        next_agent = INTENT_AGENT_MAP[intent]
        logger.info("Classified intent: %s, Next agent: %s", intent, next_agent)
        return {
            "intent": intent,
            "next_agent": next_agent,
            "memories": memories,
        }

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #

    def _execute_agent(self, state: AgentState) -> Dict[str, Any]:
        """Dispatches the task to the selected specialist agent."""
        agent_name = state["next_agent"]
        content = str(state["messages"][-1].content)
        agent = self.agents.get(agent_name)

        if agent is None:
            result = f"No agent registered under '{agent_name}'."
        elif hasattr(agent, "execute_command"):
            result = agent.execute_command(content)
        elif hasattr(agent, "analyze_architecture"):
            result = agent.analyze_architecture(
                content, llm=self.llm, memories=state.get("memories")
            )
        else:
            result = f"Agent '{agent_name}' exposes no executable interface."

        if self.memory_manager is not None:
            self.memory_manager.store_episode(
                user_input=content,
                agent_output=result,
                metadata={"intent": state["intent"], "agent": agent_name},
                session_id=state.get("session_id"),
            )

        return {"results": {agent_name: result}}

    # ------------------------------------------------------------------ #
    # Graph wiring
    # ------------------------------------------------------------------ #

    def _build_graph(self) -> None:
        """Constructs the LangGraph workflow."""
        self.workflow.add_node("classify", self._classify_intent)
        self.workflow.add_node("execute", self._execute_agent)

        self.workflow.set_entry_point("classify")
        self.workflow.add_edge("classify", "execute")
        self.workflow.add_edge("execute", END)

        self.graph = self.workflow.compile()

    def run(self, user_input: str, session_id: Optional[str] = None) -> str:
        """Runs one full turn: retrieve -> classify -> execute -> remember.

        Returns:
            The selected agent's textual output.
        """
        initial_state: AgentState = {
            "messages": [HumanMessage(content=user_input)],
            "session_id": session_id,
            "intent": "",
            "next_agent": "",
            "memories": {},
            "results": {},
        }
        final_state = self.graph.invoke(initial_state)
        results: Dict[str, Any] = final_state.get("results", {})
        agent_name = final_state.get("next_agent", "")
        if agent_name in results:
            return str(results[agent_name])
        return str(results)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    orchestrator = Orchestrator()
    print(orchestrator.run("Show me the files in the current directory"))
