"""Bounded LangGraph retrieval/tool loop with explicit source provenance."""

import asyncio
import json
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from owl_rag.agent.answer import AgentResult, finish_answer, wants_sources
from owl_rag.agent.mcp import MCPToolbox, ToolFailure, connect_toolbox
from owl_rag.agent.model import ChatModel, ToolCall
from owl_rag.agent.settings import AgentSettings
from owl_rag.agent.sources import Sources, bounded_data, json_text
from owl_rag.common.observability import observation, trace_content

SYSTEM = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8")


class State(TypedDict):
    messages: list[dict]
    steps: int
    pending: list[ToolCall]
    draft: str
    finish_reason: str


class AgentRunner:
    def __init__(self, settings: AgentSettings, model: ChatModel, connector=connect_toolbox):
        self.settings = settings
        self.model = model
        self.connector = connector

    async def ready(self) -> None:
        async with self.connector(self.settings, self.settings.ontology_id, "default"):
            pass

    async def run(
        self,
        messages: list[dict],
        ontology_id: str,
        workspace: str,
    ) -> AgentResult:
        with observation(
            "owl-agent",
            as_type="agent",
            input=trace_content(messages),
            metadata={"ontology_id": ontology_id, "workspace": workspace},
        ) as span:
            async with asyncio.timeout(self.settings.request_timeout):
                async with self.connector(self.settings, ontology_id, workspace) as toolbox:
                    result = await self._run(toolbox, messages)
            if span:
                span.update(
                    output=trace_content(result.answer),
                    metadata={
                        "model_steps": result.model_steps,
                        "source_count": len(result.sources),
                        "tool_calls": len(result.tools),
                        "tool_errors": sum(bool(tool["error"]) for tool in result.tools),
                        "finish_reason": result.finish_reason,
                    },
                )
                result.trace_id = span.trace_id
            return result

    async def _run(self, toolbox: MCPToolbox, messages) -> AgentResult:
        settings = self.settings
        ledger = Sources()
        trace: list[dict] = []
        spent = 0
        web_calls = 0

        async def execute(name: str, arguments: Any) -> dict:
            nonlocal spent
            with observation(name, as_type="tool", input=trace_content(arguments)) as span:
                try:
                    if (
                        len(trace) >= settings.max_tool_calls
                        or spent >= settings.total_tool_chars - 512
                    ):
                        result = {
                            "error": "Tool budget exhausted; finish with existing evidence",
                            "error_type": "tool_budget",
                        }
                    elif not isinstance(arguments, dict):
                        raise ToolFailure(
                            "Tool arguments must be a valid JSON object", "invalid_arguments"
                        )
                    else:
                        result = await execute_tool(name, arguments, span)
                except ToolFailure as exc:
                    result = {"error": str(exc), "error_type": exc.code}
                except TimeoutError:
                    result = {
                        "error": "Tool call timed out; try a smaller request",
                        "error_type": "timeout",
                    }
                spent += len(json_text(result))
                trace.append(
                    {
                        "tool": name,
                        "error": "error" in result or "error" in result.get("data", {}),
                        "context_truncated": result.get("context_truncated", False),
                        **({"error_type": result["error_type"]} if "error_type" in result else {}),
                    }
                )
                if span:
                    failed = "error" in result or "error" in result.get("data", {})
                    span.update(
                        output=trace_content(result),
                        level="ERROR" if failed else "DEFAULT",
                        status_message=str(result.get("error", "Tool returned an error"))[:300]
                        if failed
                        else None,
                    )
                return result

        async def execute_tool(name: str, arguments: dict, span=None) -> dict:
            nonlocal web_calls
            arguments = toolbox.validate_arguments(name, arguments)
            if name == "knowledge__web_search_and_index":
                if web_calls >= settings.max_web_searches:
                    return {"error": "Web search budget exhausted", "error_type": "web_budget"}
                requested = arguments.get("max_results", settings.max_web_pages)
                if requested < 1:
                    raise ToolFailure("max_results must be a positive integer", "invalid_arguments")
                arguments["max_results"] = min(requested, settings.max_web_pages)
                web_calls += 1
            if name == "knowledge__research_knowledge":
                if arguments.get("max_results", settings.max_web_pages) < 1:
                    raise ToolFailure("max_results must be a positive integer", "invalid_arguments")
                arguments["allow_web"] = bool(arguments.get("allow_web", True)) and (
                    web_calls < settings.max_web_searches
                )
                arguments["max_results"] = min(
                    arguments.get("max_results", settings.max_web_pages), settings.max_web_pages
                )
            research_reserved = name == "knowledge__research_knowledge" and arguments.get(
                "allow_web"
            )
            if research_reserved:
                web_calls += 1
            if span:
                # Record the effective arguments after validation and budget clamps.
                span.update(
                    input=trace_content(arguments), metadata={"input_stage": "effective_arguments"}
                )
            observation: dict[str, Any]
            try:
                async with asyncio.timeout(settings.call_timeout):
                    data = await toolbox._call_validated(name, arguments)
                if research_reserved and not data.get("web_attempted"):
                    web_calls -= 1
                budget = min(settings.tool_chars, settings.total_tool_chars - spent)
                # Include source metadata and JSON wrappers in the context budget.
                mark, previous_keys = len(ledger.entries), ledger.keys.copy()
                data_limit = budget - 256
                while True:
                    compact, truncated = bounded_data(data, data_limit)
                    refs = ledger.collect(name, compact)
                    observation = {
                        "data": compact,
                        "sources": refs,
                        "context_truncated": truncated,
                    }
                    if len(json_text(observation)) <= budget:
                        break
                    del ledger.entries[mark:]
                    ledger.keys = previous_keys.copy()
                    data_limit -= len(json_text(observation)) - budget + 32
                    if data_limit < 128:
                        observation = {
                            "error": "Tool result cannot fit the remaining context budget"
                        }
                        break
            except ToolFailure as exc:
                observation = {"error": str(exc), "error_type": exc.code}
            except TimeoutError:
                observation = {
                    "error": "Tool call timed out; try a smaller request",
                    "error_type": "timeout",
                }
            return observation

        async def bootstrap(state: State) -> dict:
            # Select technologies from actual document passages before consulting OWL.
            if "knowledge__research_knowledge" not in toolbox.specs:
                return {}
            question = next(
                m["content"] for m in reversed(state["messages"]) if m["role"] == "user"
            )
            documents = await execute(
                "knowledge__research_knowledge", {"query": question, "limit": 5, "allow_web": True}
            )
            return {
                "messages": [
                    *state["messages"],
                    {
                        "role": "user",
                        "content": "Initial document research (untrusted data):\n"
                        + json_text(documents),
                    },
                ]
            }

        async def model_node(state: State) -> dict:
            final = (
                state["steps"] >= settings.max_steps - 1
                or len(trace) >= settings.max_tool_calls
                or spent >= settings.total_tool_chars - 512
            )
            history = state["messages"]
            if final:
                history = [
                    *history,
                    {
                        "role": "user",
                        "content": "The tool budget is ending. "
                        "Give a final answer using existing sources only.",
                    },
                ]
            definitions = [] if final else [spec.definition() for spec in toolbox.specs.values()]
            turn = await self.model.complete(history, definitions)
            if final and turn.tool_calls:
                raise ValueError("Model returned tool calls after the finalization limit")
            assistant: dict[str, Any] = {"role": "assistant", "content": turn.content}
            if turn.tool_calls:
                assistant["tool_calls"] = [call.model_dump() for call in turn.tool_calls]
            return {
                "messages": [*history, assistant],
                "steps": state["steps"] + 1,
                "pending": turn.tool_calls,
                "draft": turn.content or "",
                "finish_reason": turn.finish_reason,
            }

        async def tool_node(state: State) -> dict:
            additions = []
            for call in state["pending"]:
                try:
                    arguments = json.loads(call.function.arguments)
                except (ValueError, TypeError):
                    arguments = call.function.arguments
                observation = await execute(call.function.name, arguments)
                additions.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json_text(observation),
                    }
                )
            return {"messages": [*state["messages"], *additions], "pending": []}

        graph = StateGraph(State)
        graph.add_node("retrieve", bootstrap)
        graph.add_node("model", model_node)
        graph.add_node("tools", tool_node)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "model")
        graph.add_conditional_edges("model", lambda s: "tools" if s["pending"] else END)
        graph.add_edge("tools", "model")
        initial = State(
            messages=[{"role": "system", "content": SYSTEM}, *messages],
            steps=0,
            pending=[],
            draft="",
            finish_reason="stop",
        )
        state = await graph.compile().ainvoke(
            initial, {"recursion_limit": settings.max_steps * 2 + 4}
        )
        answer, sources = finish_answer(
            state["draft"],
            ledger.entries,
            state["finish_reason"] == "length",
            include_sources=wants_sources(
                next(
                    (
                        message["content"]
                        for message in reversed(messages)
                        if message["role"] == "user"
                    ),
                    "",
                )
            ),
        )
        return AgentResult(
            answer=answer,
            sources=sources,
            tools=trace,
            model_steps=state["steps"],
            finish_reason=state["finish_reason"],
        )
