import json
import secrets
from contextlib import asynccontextmanager

import litellm
import pytest
from langfuse import Langfuse
from mcp.shared.memory import create_connected_server_and_client_session
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from owl_rag.agent.mcp import MCPToolbox
from owl_rag.agent.model import LiteLLMChat, Turn
from owl_rag.agent.runner import AgentRunner
from owl_rag.agent.settings import AgentSettings
from owl_rag.common import observability
from owl_rag.knowledge.server import create_server as knowledge_server
from owl_rag.knowledge.service import KnowledgeService
from owl_rag.ontology.server import create_server as owl_server
from owl_rag.ontology.service import OntologyService


@pytest.fixture
def trace_exporter(monkeypatch):
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key="pk-lf-" + secrets.token_hex(16),
        secret_key=secrets.token_hex(32),
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
    )
    monkeypatch.setattr(observability, "tracing_client", lambda: client)
    yield client, exporter
    client.shutdown()


def test_optional_tracing_and_explicit_content_capture(monkeypatch):
    assert observability.tracing_client() is None
    assert observability.trace_content("private question") is None
    monkeypatch.setenv("LANGFUSE_CAPTURE_CONTENT", "true")
    assert observability.trace_content("question") == "question"


def test_sdk_spans_preserve_parentage_and_sanitize_errors(trace_exporter):
    client, exporter = trace_exporter
    private = secrets.token_urlsafe(24)
    with pytest.raises(RuntimeError):
        with observability.observation("request") as parent:
            with observability.observation("mcp-tool", as_type="tool"):
                raise RuntimeError("provider details " + private)
    client.flush()
    spans = exporter.get_finished_spans()
    assert {s.name for s in spans} == {"request", "mcp-tool"}
    child = next(s for s in spans if s.name == "mcp-tool")
    root = next(s for s in spans if s.name == "request")
    assert child.parent.span_id == root.context.span_id
    assert parent.trace_id == f"{root.context.trace_id:032x}"
    assert private not in str([(s.attributes, s.events, s.status) for s in spans])
    assert "RuntimeError" in str(child.attributes)


def test_grouped_errors_show_leaf_types_without_provider_details(trace_exporter):
    client, exporter = trace_exporter
    private = secrets.token_urlsafe(24)
    with pytest.raises(ExceptionGroup):
        with observability.observation("request"):
            raise ExceptionGroup("provider " + private, [ValueError(private)])
    client.flush()
    span = exporter.get_finished_spans()[0]
    assert span.attributes["langfuse.observation.status_message"] == "ValueError"
    assert private not in str((span.attributes, span.events))


async def test_empty_generation_is_marked_as_error_before_retry(trace_exporter, monkeypatch):
    client, exporter = trace_exporter
    calls = 0

    async def completion(**kwargs):
        nonlocal calls
        calls += 1
        return litellm.ModelResponse(
            choices=[{"message": {"content": "" if calls == 1 else "Answer"}}]
        )

    monkeypatch.setattr(litellm, "acompletion", completion)
    await LiteLLMChat(AgentSettings()).complete([], [])
    client.flush()
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    failed = next(s for s in spans if s.attributes.get("langfuse.observation.level") == "ERROR")
    assert failed.attributes["langfuse.observation.status_message"] == "EmptyAssistantTurn"


async def test_generation_uses_sdk_usage_without_hidden_reasoning(trace_exporter, monkeypatch):
    client, exporter = trace_exporter
    hidden = secrets.token_urlsafe(24)

    async def completion(**kwargs):
        return litellm.ModelResponse(
            choices=[{"message": {"content": "Visible answer", "reasoning_content": hidden}}],
            usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        )

    monkeypatch.setattr(litellm, "acompletion", completion)
    monkeypatch.setenv("LANGFUSE_CAPTURE_CONTENT", "true")
    with observability.observation("request", as_type="agent"):
        await LiteLLMChat(AgentSettings()).complete([{"role": "user", "content": "Question"}], [])
    client.flush()
    spans = exporter.get_finished_spans()
    generation = next(s for s in spans if s.name == "agent-model")
    attributes = json.dumps(dict(generation.attributes))
    assert "Visible answer" in attributes and "Question" in attributes
    assert hidden not in attributes
    assert "11" in attributes and "7" in attributes
    generation_input = json.loads(generation.attributes["langfuse.observation.input"])
    assert generation_input["messages"][0]["content"] == "Question"
    assert "max_tokens" in generation_input


async def test_retrieval_trace_separates_document_hyde_from_ontology_lookup(
    trace_exporter, monkeypatch, minimal, store
):
    client, exporter = trace_exporter
    monkeypatch.setenv("LANGFUSE_CAPTURE_CONTENT", "true")

    class Generator:
        def generate(self, system, prompt):
            return '{"query":"Computer","hypothesis":"Computer is hardware."}'

    class Model:
        calls = 0

        async def complete(self, messages, tools, temperature=None):
            self.calls += 1
            if self.calls == 1:
                return Turn.model_validate(
                    {
                        "tool_calls": [
                            {
                                "id": "lookup",
                                "function": {
                                    "name": "owl__search_entities",
                                    "arguments": '{"query":"Computer"}',
                                },
                            }
                        ]
                    }
                )
            return Turn(content="Computer is hardware. [S1]")

    async with (
        create_connected_server_and_client_session(owl_server(OntologyService([minimal]))) as owl,
        create_connected_server_and_client_session(
            knowledge_server(KnowledgeService(store, Generator()))
        ) as knowledge,
    ):
        toolbox = MCPToolbox({"owl": owl, "knowledge": knowledge}, "demo", "default")
        await toolbox.discover()

        @asynccontextmanager
        async def connector(*args):
            yield toolbox

        await AgentRunner(AgentSettings(), Model(), connector).run(
            [{"role": "user", "content": "Tell me about Computer. Use a table and cite sources."}],
            "demo",
            "default",
        )
    client.flush()
    tool = next(s for s in exporter.get_finished_spans() if s.name == "owl__search_entities")
    arguments = json.loads(tool.attributes["langfuse.observation.input"])
    assert arguments["query"] == "Computer"
    assert "hypothesis" not in arguments and "mode" not in arguments
    research = next(
        s for s in exporter.get_finished_spans() if s.name == "knowledge__research_knowledge"
    )
    result = json.loads(research.attributes["langfuse.observation.output"])
    assert result["data"]["search_query"] == "Computer"
    assert result["data"]["hyde_used"] is True
