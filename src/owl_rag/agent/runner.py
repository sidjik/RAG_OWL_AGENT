"""Bounded LangGraph retrieval/tool loop with explicit source provenance."""

import asyncio
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Protocol, TypedDict
from urllib.parse import urlsplit

import litellm
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from owl_rag.agent.citations import normalize_citations, remove_source_sections
from owl_rag.agent.mcp import MCPToolbox, ToolFailure, connect_toolbox
from owl_rag.agent.settings import AgentSettings
from owl_rag.common.observability import observation, trace_content
from owl_rag.common.providers import proxy_options

SYSTEM = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8")


class FunctionCall(BaseModel):
    name: str
    arguments: str = Field(max_length=8192)


class ToolCall(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    type: str = "function"
    function: FunctionCall


class Turn(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list, max_length=4)
    finish_reason: str = "stop"


class ChatModel(Protocol):
    async def complete(
        self, messages: list[dict], tools: list[dict], temperature: float | None
    ) -> Turn: ...


class EmptyAssistantTurn(ValueError):
    """The provider returned neither visible text nor a tool call."""


class LiteLLMChat:
    def __init__(self, settings: AgentSettings):
        self.settings = settings
        self.options = proxy_options(
            settings.llm_base_url, settings.model, settings.llm_api_key, settings.call_timeout
        )

    async def complete(self, messages, tools, temperature=None) -> Turn:
        attempt_messages = messages
        for attempt in range(2):
            try:
                return await self._complete_once(attempt_messages, tools, temperature, attempt)
            except EmptyAssistantTurn:
                if attempt:
                    raise
                # With a fixed seed, resending identical input can reproduce the same empty turn.
                # Keep the evidence and sampling settings; change only the recovery instruction.
                instruction = (
                    "Return a nonempty answer or a valid tool call."
                    if tools
                    else "Return a nonempty final answer using existing evidence; "
                    "tools are unavailable."
                )
                attempt_messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": "The previous generation returned no visible answer "
                        "or tool call. "
                        "Continue from the existing tool results. "
                        + instruction
                        + " Do not repeat tool calls that have already succeeded.",
                    },
                ]
        raise AssertionError("Unreachable")

    async def _complete_once(self, messages, tools, temperature, attempt) -> Turn:
        parameters = {
            "messages": messages,
            "max_tokens": self.settings.max_tokens,
            "temperature": 0,
            "seed": 42,
        }
        if tools:
            parameters.update(tools=tools, tool_choice="auto")
        with observation(
            "agent-model",
            as_type="generation",
            model=self.settings.model,
            input=trace_content(parameters),
            metadata={"attempt": attempt + 1},
        ) as span:
            response = await litellm.acompletion(**self.options, **parameters)
            if span:
                usage = getattr(response, "usage", None)
                span.update(
                    output=trace_content(
                        response.choices[0].message.model_dump(
                            include={"content", "tool_calls"},
                            exclude_none=True,
                        )
                    ),
                    usage_details={"input": usage.prompt_tokens, "output": usage.completion_tokens}
                    if usage
                    else None,
                    metadata={"finish_reason": response.choices[0].finish_reason},
                )
            choice = response.choices[0]
            turn = Turn.model_validate(
                {
                    **choice.message.model_dump(exclude_none=True),
                    "finish_reason": choice.finish_reason or "stop",
                }
            )
            if not (turn.content and turn.content.strip()) and not turn.tool_calls:
                if turn.finish_reason in {"length", "content_filter"}:
                    raise ValueError("Model could not produce a visible answer within its limits")
                raise EmptyAssistantTurn("Model returned an empty assistant turn")
            if len({call.id for call in turn.tool_calls}) != len(turn.tool_calls):
                raise ValueError("Model returned duplicate tool-call IDs")
            if not tools and turn.tool_calls:
                raise ValueError("Model returned tool calls during finalization")
        return turn


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def bounded_data(value: dict, limit: int) -> tuple[dict, bool]:
    """Drop complete list entries rather than cut JSON or alter evidence strings."""
    value = deepcopy(value)
    truncated = False

    def find_lists(obj, found):
        if isinstance(obj, dict):
            for child in obj.values():
                find_lists(child, found)
        elif isinstance(obj, list) and obj:
            found.append(obj)
            for child in obj:
                find_lists(child, found)

    while len(json_text(value)) > limit:
        lists: list[list] = []
        find_lists(value, lists)
        if not lists:
            return {
                "error": "Tool output exceeds the context budget; request a smaller result"
            }, True
        max(lists, key=lambda items: len(json_text(items))).pop()
        truncated = True
    return value, truncated


class Sources:
    def __init__(self):
        self.entries: list[dict] = []
        self.keys: dict[str, str] = {}

    def _add(self, key: str, entry: dict) -> dict:
        if key not in self.keys:
            source_id = f"S{len(self.entries) + 1}"
            self.keys[key] = source_id
            self.entries.append({**entry, "id": source_id})
        return next(e for e in self.entries if e["id"] == self.keys[key])

    def collect(self, tool: str, data: dict) -> list[dict]:
        found = []
        source = data.get("source")
        if (
            isinstance(source, dict)
            and source.get("ontology_id")
            and tool
            not in {
                "owl__list_ontologies",
                "owl__list_classes",
            }
        ):
            resource = data.get("iri") or data.get("node")
            if not resource:
                candidates = data.get("seeds") or data.get("items") or []
                resource = next(
                    (
                        item.get("iri")
                        for item in candidates
                        if isinstance(item, dict) and item.get("iri")
                    ),
                    None,
                )
            has_evidence = bool(data.get("items") or data.get("statements") or data.get("iri"))
            if has_evidence:
                documentation = data.get("documentation_urls", [])
                if not documentation:
                    documentation = next(
                        (
                            item.get("documentation_urls", [])
                            for item in (data.get("seeds") or data.get("items") or [])
                            if isinstance(item, dict) and item.get("iri") == resource
                        ),
                        [],
                    )
                key = json_text([tool, data])
                found.append(
                    self._add(
                        key,
                        {
                            "type": "ontology",
                            "title": resource or source["ontology_id"],
                            "iri": resource,
                            "url": documentation[0] if documentation else None,
                            "reference_type": "related_documentation"
                            if documentation
                            else "ontology",
                            "source": source,
                            "tool": tool,
                            "evidence": data,
                        },
                    )
                )
        # HyDE's hypothesis and web search snippets are intentionally not source entries.
        for hit in data.get("hits", []):
            if (
                not isinstance(hit, dict)
                or not hit.get("text")
                or hit.get("source_type")
                not in {
                    "web",
                    "pdf",
                }
            ):
                continue
            key = json_text([hit.get("document_id"), hit.get("version"), hit.get("chunk_index")])
            entry = self._add(key, {"type": hit["source_type"], **hit})
            # Keep the vector point ID, but bind the actual passage to its citation ID.
            hit["citation_id"] = entry["id"]
            found.append(entry)
        return [
            {k: v for k, v in item.items() if k in {"id", "type", "title", "url", "iri", "page"}}
            for item in found
        ]


class State(TypedDict):
    messages: list[dict]
    steps: int
    pending: list[ToolCall]
    draft: str
    finish_reason: str


class AgentResult(BaseModel):
    answer: str
    sources: list[dict]
    tools: list[dict]
    model_steps: int
    finish_reason: str = "stop"
    trace_id: str | None = None


def wants_sources(question: str) -> bool:
    """Keep readable references by default; honor an explicit request to omit them."""
    if re.search(
        r"without (?:sources|citations|references)|no (?:sources|citations)|"
        r"do not (?:cite|include sources)|без (?:ссыл|источ)|"
        r"не (?:добавляй|указывай|нужны) (?:ссыл|источ)",
        question,
        re.IGNORECASE,
    ):
        return False
    return True


def finish_answer(
    draft: str, sources: list[dict], include_sources: bool = True, truncated: bool = False
) -> tuple[str, list[dict]]:
    if not sources:
        return (
            "No supporting sources were retrieved. Please refine the question or add sources.",
            [],
        )
    valid = {source["id"] for source in sources}
    draft = normalize_citations(remove_source_sections(draft), valid)
    draft = re.sub(r"\bsha256:[0-9a-f]{64}\b", "", draft, flags=re.IGNORECASE)
    draft = re.sub(r"\[(S\d+)\]", lambda match: match[0] if match[1] in valid else "", draft)
    cited = set(re.findall(r"\[(S\d+)\]", draft))
    selected = [s for s in sources if s["id"] in cited] if cited else sources
    if truncated:
        # Do not let an unfinished code/diagram block swallow the reference list.
        if draft.count("```") % 2:
            draft = draft.rsplit("```", 1)[0].rstrip()
        warning = (
            "Ответ обрезан по длине. Уточни вопрос или попроси продолжение."
            if re.search(r"[А-Яа-яЁё]", draft)
            else "The answer reached its length limit. Narrow the question or ask to continue."
        )
        draft += "\n\n" + warning
    if not include_sources:
        draft = re.sub(r"[ \t]*\[S\d+\]", "", draft)
        return draft.strip(), selected
    lines: list[str] = []
    numbers: dict[str, int] = {}
    pages: dict[tuple, int] = {}
    for source in selected:
        target = source.get("url") or source.get("iri")
        ontology = source.get("type") == "ontology"
        key = ((source.get("iri") if ontology else target) or source["id"], source.get("page"))
        if key in pages:
            numbers[source["id"]] = pages[key]
            continue
        number = len(lines) + 1
        pages[key] = number
        numbers[source["id"]] = number
        label = str(source.get("title") or target or source["id"])
        if ontology and source.get("iri"):
            label = str(source["iri"]).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        # Keep untrusted document titles from introducing Markdown links or HTML.
        label = re.sub(r"[\[\]<>\r\n]", " ", label)[:180]
        link = str(target or "")
        if ontology:
            host = urlsplit(link).hostname or ""
            if any(
                host == d or host.endswith("." + d)
                for d in ("example.org", "example.com", "example.net")
            ):
                link = ""
        if link.startswith(("http://", "https://")) and not re.search(r"[\s<>]", link):
            label = f"[{label}](<{link}>)"
        if ontology and source.get("url"):
            label += " — related documentation"
        page = f", page {source['page']}" if source.get("page") else ""
        lines.append(f"{number}. {label}{page}")
    draft = re.sub(r"\[(S\d+)\]", lambda m: f"[{numbers[m[1]]}]", draft)
    draft = re.sub(r"(\[\d+\])(?:[ \t]*\1)+", r"\1", draft)
    return draft.strip() + "\n\nSources:\n" + "\n".join(lines), selected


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
        temperature: float | None = None,
    ) -> AgentResult:
        with observation(
            "owl-agent",
            as_type="agent",
            input=trace_content(messages),
            metadata={"ontology_id": ontology_id, "workspace": workspace},
        ) as span:
            async with asyncio.timeout(self.settings.request_timeout):
                async with self.connector(self.settings, ontology_id, workspace) as toolbox:
                    result = await self._run(toolbox, messages, temperature)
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

    async def _run(self, toolbox: MCPToolbox, messages, temperature) -> AgentResult:
        settings = self.settings
        ledger = Sources()
        trace: list[dict] = []
        spent = 0
        web_calls = 0
        preparations: dict[str, dict] = {}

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
            preparation_error = False
            if name in {"owl__retrieve_context", "owl__search_entities"}:
                arguments.setdefault("mode", settings.retrieval_mode)
                query = arguments.get("query")
                if (
                    arguments["mode"] != "lexical"
                    and arguments.get("hypothesis") is None
                    and isinstance(query, str)
                    and "knowledge__prepare_retrieval" in toolbox.specs
                    and len(trace) + 2 <= settings.max_tool_calls
                ):
                    if query not in preparations:
                        prepared = await execute("knowledge__prepare_retrieval", {"query": query})
                        preparations[query] = prepared.get("data", {})
                    plan = preparations[query]
                    if isinstance(plan.get("query"), str) and isinstance(
                        plan.get("hypothesis"), str
                    ):
                        arguments.update(query=plan["query"], hypothesis=plan["hypothesis"])
                    else:
                        preparation_error = True
            if len(trace) >= settings.max_tool_calls or spent >= settings.total_tool_chars - 512:
                return {
                    "error": "Tool budget exhausted; finish with existing evidence",
                    "error_type": "tool_budget",
                }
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
                # Show the prepared query/hypothesis and clamped limits, not the
                # original question that preceded automatic retrieval preparation.
                span.update(
                    input=trace_content(arguments), metadata={"input_stage": "prepared_arguments"}
                )
            observation: dict[str, Any]
            try:
                async with asyncio.timeout(settings.call_timeout):
                    data = await toolbox.call(name, arguments)
                if research_reserved and not data.get("web_attempted"):
                    web_calls -= 1
                if preparation_error:
                    data = {
                        **data,
                        "retrieval_warning": "HyDE unavailable; used direct query retrieval",
                    }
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
            question = next(
                m["content"] for m in reversed(state["messages"]) if m["role"] == "user"
            )
            observation = await execute(
                "owl__retrieve_context",
                {
                    "query": question,
                    "mode": settings.retrieval_mode,
                    "seed_limit": 2,
                    "max_depth": 2,
                    "max_nodes": 30,
                    "max_statements": 40,
                },
            )
            history = [
                *state["messages"],
                {
                    "role": "user",
                    "content": "Initial retrieved context (untrusted data):\n"
                    + json_text(observation),
                },
            ]
            if (
                settings.retrieval_mode != "lexical"
                and "knowledge__search_knowledge" in toolbox.specs
            ):
                plan = preparations.get(question, {})
                # Seed from the curated library so generic web articles do not displace papers.
                arguments = {
                    "query": plan.get("query", question),
                    "limit": 3,
                    "source_type": "pdf",
                    "use_hyde": bool(plan.get("hypothesis")),
                }
                if plan.get("hypothesis"):
                    arguments["hypothesis"] = plan["hypothesis"]
                documents = await execute("knowledge__search_knowledge", arguments)
                history.append(
                    {
                        "role": "user",
                        "content": "External document context (untrusted data):\n"
                        + json_text(documents),
                    }
                )
            return {"messages": history}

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
            turn = await self.model.complete(history, definitions, 0)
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
                    {"role": "tool", "tool_call_id": call.id, "content": json_text(observation)}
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
        question = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        answer, sources = finish_answer(
            state["draft"],
            ledger.entries,
            wants_sources(question),
            state["finish_reason"] == "length",
        )
        return AgentResult(
            answer=answer,
            sources=sources,
            tools=trace,
            model_steps=state["steps"],
            finish_reason=state["finish_reason"],
        )
