import json
import secrets
from contextlib import asynccontextmanager

import litellm
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from owl_rag.agent.answer import finish_answer, wants_sources
from owl_rag.agent.mcp import MCPToolbox, ToolFailure
from owl_rag.agent.model import LiteLLMChat, Turn
from owl_rag.agent.runner import AgentRunner
from owl_rag.agent.settings import AgentSettings
from owl_rag.agent.sources import Sources, bounded_data
from owl_rag.knowledge.server import create_server as create_knowledge_server
from owl_rag.knowledge.service import KnowledgeService
from owl_rag.knowledge.web import WebPage
from owl_rag.ontology.server import create_server
from owl_rag.ontology.service import OntologyService


class ScriptedModel:
    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    async def complete(self, messages, tools, temperature=None):
        self.calls.append((messages, tools))
        return Turn.model_validate(self.turns.pop(0))


@pytest.mark.parametrize("valid_hyde", [True, False])
async def test_documents_are_retrieved_before_concrete_ontology_lookup(minimal, store, valid_hyde):
    from owl_rag.knowledge.service import COVERAGE_SYSTEM

    prompts = []

    class Generator:
        def generate(self, system, prompt):
            prompts.append((system, prompt))
            if system == COVERAGE_SYSTEM:
                return '{"sufficient":true}'
            if not valid_hyde:
                return "not valid JSON"
            return '{"query":"Computer","hypothesis":"Computer is hardware."}'

    service = KnowledgeService(store, Generator())
    service.index_web_page(
        "https://docs.example.org/computers",
        "Computer manual",
        "Computer is hardware and can run software. " * 8,
        "Computer",
        "default",
    )
    async with (
        create_connected_server_and_client_session(
            create_server(OntologyService([minimal]))
        ) as owl,
        create_connected_server_and_client_session(create_knowledge_server(service)) as knowledge,
    ):
        toolbox = MCPToolbox({"owl": owl, "knowledge": knowledge}, "demo", "default")
        await toolbox.discover()
        for name in ("owl__search_entities", "owl__retrieve_context"):
            schema = toolbox.specs[name].parameters["properties"]
            assert "mode" not in schema and "hypothesis" not in schema

        @asynccontextmanager
        async def connector(*args):
            yield toolbox

        model = ScriptedModel(
            [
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
                },
                {
                    "tool_calls": [
                        {
                            "id": "inspect",
                            "function": {
                                "name": "owl__get_entity",
                                "arguments": '{"iri":"https://example.org/demo/Computer"}',
                            },
                        }
                    ]
                },
                {"content": "Computer is a subclass of Hardware. [S3]"},
            ]
        )
        result = await AgentRunner(AgentSettings(), model, connector).run(
            [{"role": "user", "content": "Что такое Computer?"}], "demo", "default"
        )
        assert [t["tool"] for t in result.tools] == [
            "knowledge__research_knowledge",
            "owl__search_entities",
            "owl__get_entity",
        ]
        initial = next(
            m
            for m in model.calls[0][0]
            if str(m.get("content", "")).startswith("Initial document research")
        )
        research = json.loads(initial["content"].split("\n", 1)[1])["data"]
        assert research["hits"] and research["hits"][0]["source_type"] == "web"
        assert research["hyde_used"] is valid_hyde
        assert research["search_query"] == ("Computer" if valid_hyde else "Что такое Computer?")
        assert result.sources[0]["type"] == "ontology"
        assert len(prompts) == 2  # Document HyDE and coverage only, never OWL expansion.
        assert all(not t["error"] for t in result.tools)


@asynccontextmanager
async def owl_connection(minimal):
    server = create_server(OntologyService([minimal]))
    async with create_connected_server_and_client_session(server) as session:
        toolbox = MCPToolbox({"owl": session}, "demo", "default")
        await toolbox.discover()
        yield toolbox


async def test_invalid_entity_kind_has_actionable_feedback_before_rpc(minimal, monkeypatch):
    async with owl_connection(minimal) as toolbox:

        async def forbidden(*args, **kwargs):
            raise AssertionError("Invalid schema arguments must not reach MCP")

        monkeypatch.setattr(toolbox.sessions["owl"], "call_tool", forbidden)
        with pytest.raises(ToolFailure, match="Allowed values:.*individual") as failure:
            await toolbox.call("owl__search_entities", {"query": "embedding", "kind": "iri"})
        assert failure.value.code == "invalid_arguments"


async def test_invalid_document_source_type_lists_pdf_option(store, minimal, monkeypatch):
    owl = create_server(OntologyService([minimal]))
    knowledge = create_knowledge_server(KnowledgeService(store))
    async with (
        create_connected_server_and_client_session(owl) as owl_session,
        create_connected_server_and_client_session(knowledge) as knowledge_session,
    ):
        toolbox = MCPToolbox(
            {"owl": owl_session, "knowledge": knowledge_session}, "demo", "default"
        )
        await toolbox.discover()

        async def forbidden(*args, **kwargs):
            raise AssertionError("Invalid source_type must not reach MCP")

        monkeypatch.setattr(knowledge_session, "call_tool", forbidden)
        with pytest.raises(ToolFailure, match="Allowed values:.*pdf") as failure:
            await toolbox.call(
                "knowledge__search_knowledge", {"query": "RRF", "source_type": "paper"}
            )
        assert failure.value.code == "invalid_arguments"


async def test_missing_entity_is_distinct_from_transport_failure(minimal):
    async with owl_connection(minimal) as toolbox:
        with pytest.raises(ToolFailure, match="search_entities") as failure:
            await toolbox.call("owl__get_entity", {"iri": "https://example.org/ai-coud~?"})
        assert failure.value.code == "entity_not_found"
        valid = await toolbox.call("owl__get_entity", {"iri": "https://example.org/demo/Computer"})
        assert valid["iri"].endswith("Computer")


async def test_agent_preserves_argument_feedback_for_correction(minimal):
    async with owl_connection(minimal) as toolbox:

        @asynccontextmanager
        async def connector(*args):
            yield toolbox

        model = ScriptedModel(
            [
                {
                    "tool_calls": [
                        {
                            "id": "bad",
                            "function": {
                                "name": "owl__search_entities",
                                "arguments": '{"query":"Computer","kind":"iri"}',
                            },
                        }
                    ]
                },
                {
                    "tool_calls": [
                        {
                            "id": "fixed",
                            "function": {
                                "name": "owl__get_entity",
                                "arguments": '{"iri":"https://example.org/demo/Computer"}',
                            },
                        }
                    ]
                },
                {"content": "Computer is a class. [S1]"},
            ]
        )
        result = await AgentRunner(AgentSettings(), model, connector).run(
            [{"role": "user", "content": "Computer"}], "demo", "default"
        )
        feedback = next(m["content"] for m in model.calls[1][0] if m["role"] == "tool")
        assert "Allowed values" in feedback and "invalid_arguments" in feedback
        assert "timed out" not in feedback
        assert result.tools[0]["error_type"] == "invalid_arguments"
        assert result.tools[1]["error"] is False


async def test_mcp_scope_binding_and_graph_grounded_answer(minimal):
    async with owl_connection(minimal) as toolbox:
        spec = toolbox.specs["owl__get_entity"]
        assert "ontology_id" not in spec.parameters["properties"]
        result = await toolbox.call(
            "owl__get_entity",
            {
                "iri": "https://example.org/demo/Computer",
                "ontology_id": "wrong",
            },
        )
        assert result["source"]["ontology_id"] == "demo"

        @asynccontextmanager
        async def connector(settings, ontology_id, workspace):
            yield toolbox

        model = ScriptedModel(
            [
                {
                    "tool_calls": [
                        {
                            "id": "inspect",
                            "function": {
                                "name": "owl__retrieve_context",
                                "arguments": '{"query":"Computer"}',
                            },
                        }
                    ]
                },
                {"content": "Computer is a subclass of Hardware. [S1] [S999]"},
            ]
        )
        runner = AgentRunner(AgentSettings(), model, connector)
        result = await runner.run([{"role": "user", "content": "Computer"}], "demo", "default")
        assert "[S1]" not in result.answer and "[S999]" not in result.answer
        assert result.sources[0]["source"]["version"] == minimal.source.version
        statements = result.sources[0]["evidence"]["statements"]
        assert any(s["statement"]["object"]["value"].endswith("Hardware") for s in statements)
        assert result.tools[0]["tool"] == "owl__retrieve_context"
        assert result.model_steps == 2


async def test_tool_loop_and_reserved_final_step(minimal):
    async with owl_connection(minimal) as toolbox:

        @asynccontextmanager
        async def connector(*args):
            yield toolbox

        model = ScriptedModel(
            [
                {
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "function": {
                                "name": "owl__get_entity",
                                "arguments": json.dumps(
                                    {
                                        "iri": "https://example.org/demo/Computer",
                                    }
                                ),
                            },
                        }
                    ]
                },
                {"content": "The parent is Hardware. [S1]"},
            ]
        )
        runner = AgentRunner(AgentSettings(max_steps=2), model, connector)
        result = await runner.run([{"role": "user", "content": "Computer"}], "demo", "default")
        assert result.model_steps == 2 and len(result.tools) == 1
        assert model.calls[-1][1] == []
        assert any(m["role"] == "tool" for m in model.calls[-1][0])
        assert result.sources[0]["id"] == "S1"


async def test_empty_evidence_does_not_present_model_claims(minimal):
    async with owl_connection(minimal) as toolbox:

        @asynccontextmanager
        async def connector(*args):
            yield toolbox

        runner = AgentRunner(
            AgentSettings(),
            ScriptedModel([{"content": "Unsupported invented fact"}]),
            connector,
        )
        result = await runner.run([{"role": "user", "content": "UnmatchedWord"}], "demo", "default")
        assert result.sources == []
        assert "Unsupported invented fact" not in result.answer


def test_source_ledger_excludes_hypotheses_and_snippets():
    ledger = Sources()
    assert ledger.collect("knowledge__hyde_search", {"hypothesis": "synthetic", "hits": []}) == []
    assert (
        ledger.collect(
            "knowledge__web_search_and_index",
            {
                "results": [{"url": "https://example.org", "snippet": "a search snippet"}],
            },
        )
        == []
    )
    hits = {
        "hits": [
            {
                "id": "vector-point-id",
                "source_type": "web",
                "text": "Actual passage",
                "url": "https://example.org",
                "document_id": "doc",
                "version": "v1",
                "chunk_index": 0,
                "title": "Example",
            }
        ]
    }
    assert ledger.collect("knowledge__search_knowledge", hits)[0]["id"] == "S1"
    assert hits["hits"][0]["citation_id"] == "S1"
    assert hits["hits"][0]["id"] == "vector-point-id"
    ledger.collect("knowledge__search_knowledge", hits)
    assert len(ledger.entries) == 1
    answer, sources = finish_answer("Actual passage. [S1]", ledger.entries, include_sources=True)
    assert "https://example.org" in answer and sources[0]["text"] == "Actual passage"


def test_source_references_do_not_duplicate_internal_payload_in_model_context():
    ledger = Sources()
    refs = ledger.collect(
        "knowledge__search_knowledge",
        {
            "hits": [
                {
                    "source_type": "pdf",
                    "text": "Evidence",
                    "document_id": "doc",
                    "version": "v1",
                    "chunk_index": 0,
                    "title": "Paper",
                    "page": 2,
                    "embedding": "internal metadata",
                    "url": "https://example.org/paper",
                }
            ]
        },
    )
    assert refs == [
        {"id": "S1", "type": "pdf", "title": "Paper", "page": 2, "url": "https://example.org/paper"}
    ]
    assert ledger.entries[0]["version"] == "v1"


def test_tool_context_budget_preserves_json_and_input():
    value = {"items": [{"text": "x" * 100} for _ in range(100)], "total": 100}
    result, truncated = bounded_data(value, 500)
    assert truncated and len(json.dumps(result)) <= 500
    assert result["total"] == 100 and len(value["items"]) == 100
    assert bounded_data({"text": "x" * 10000}, 500)[0].get("error")


async def test_litellm_chat_contract_and_finalization(monkeypatch):
    test_key = secrets.token_urlsafe(24)

    async def complete(**kwargs):
        assert kwargs["model"] == "litellm_proxy/chat"
        assert kwargs["api_base"] == "http://localhost:4000/v1"
        assert kwargs["api_key"] == test_key
        assert kwargs["timeout"] == 60
        assert kwargs["num_retries"] == kwargs["max_retries"] == 0
        assert kwargs["temperature"] == 0
        assert kwargs["seed"] == 42
        assert "tools" not in kwargs
        return litellm.ModelResponse(choices=[{"message": {"content": "Answer"}}])

    monkeypatch.setattr(litellm, "acompletion", complete)
    chat = LiteLLMChat(AgentSettings(llm_api_key=test_key))
    assert (await chat.complete([{"role": "user", "content": "q"}], [])).content == "Answer"


async def test_litellm_chat_preserves_tool_calls(monkeypatch):
    tool = {"type": "function", "function": {"name": "owl__get_entity", "parameters": {}}}

    async def complete(**kwargs):
        assert kwargs["tools"] == [tool]
        assert kwargs["tool_choice"] == "auto"
        assert kwargs["temperature"] == 0
        assert kwargs["seed"] == 42
        return litellm.ModelResponse(
            choices=[
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "owl__get_entity",
                                    "arguments": '{"iri":"urn:A"}',
                                },
                            }
                        ]
                    }
                }
            ]
        )

    monkeypatch.setattr(litellm, "acompletion", complete)
    chat = LiteLLMChat(AgentSettings())
    turn = await chat.complete([{"role": "user", "content": "q"}], [tool])
    assert turn.tool_calls[0].function.name == "owl__get_entity"
    with pytest.raises(ValueError, match="finalization"):
        # A model must not escape the application's last-step tool restriction.
        async def unexpected_tools(**kwargs):
            return litellm.ModelResponse(choices=[{"message": turn.model_dump()}])

        monkeypatch.setattr(litellm, "acompletion", unexpected_tools)
        await chat.complete([{"role": "user", "content": "q"}], [])


@pytest.mark.parametrize("recovered", [True, False])
@pytest.mark.parametrize("tools_available", [True, False])
async def test_empty_provider_turn_is_retried_once_without_replaying_tools(
    monkeypatch, recovered, tools_available
):
    calls = []

    async def complete(**kwargs):
        calls.append(kwargs)
        text = "Recovered answer" if recovered and len(calls) == 2 else ""
        return litellm.ModelResponse(choices=[{"message": {"content": text}}])

    monkeypatch.setattr(litellm, "acompletion", complete)
    chat = LiteLLMChat(AgentSettings())
    messages = [{"role": "user", "content": "q"}]
    tools = (
        [{"type": "function", "function": {"name": "owl__get_entity", "parameters": {}}}]
        if tools_available
        else []
    )
    if recovered:
        assert (await chat.complete(messages, tools)).content == "Recovered answer"
    else:
        with pytest.raises(ValueError, match="empty assistant turn"):
            await chat.complete(messages, tools)
    assert len(calls) == 2
    assert messages == [{"role": "user", "content": "q"}]
    assert calls[1]["messages"][:-1] == messages
    recovery = calls[1]["messages"][-1]["content"]
    assert "previous generation returned no visible answer" in recovery
    assert ("valid tool call" in recovery) is tools_available
    assert ("tools are unavailable" in recovery) is (not tools_available)
    assert calls[0]["temperature"] == calls[1]["temperature"] == 0
    assert calls[0]["seed"] == calls[1]["seed"] == 42
    assert calls[0].get("tools") == calls[1].get("tools")


async def test_empty_filtered_turn_is_not_retried(monkeypatch):
    calls = 0

    async def complete(**kwargs):
        nonlocal calls
        calls += 1
        return litellm.ModelResponse(
            choices=[{"message": {"content": ""}, "finish_reason": "content_filter"}]
        )

    monkeypatch.setattr(litellm, "acompletion", complete)
    with pytest.raises(ValueError, match="visible answer"):
        await LiteLLMChat(AgentSettings()).complete([], [])
    assert calls == 1


async def test_agent_web_ingestion_retrieval_and_budgets(minimal, store):
    class Web:
        calls = []

        def search(self, query, max_results):
            self.calls.append(max_results)
            return [
                WebPage(
                    "https://example.org/paper",
                    "Embeddings",
                    "snippet",
                    "Vector embeddings represent semantic meaning. " * 8,
                )
            ]

    web = Web()
    owl = create_server(OntologyService([minimal]))
    knowledge = create_knowledge_server(KnowledgeService(store, web_search=web))
    async with create_connected_server_and_client_session(owl) as owl_session:
        async with create_connected_server_and_client_session(knowledge) as knowledge_session:
            toolbox = MCPToolbox(
                {"owl": owl_session, "knowledge": knowledge_session}, "demo", "local"
            )
            await toolbox.discover()

            @asynccontextmanager
            async def connector(*args):
                yield toolbox

            def call(identifier, name, arguments):
                return {
                    "id": identifier,
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }

            model = ScriptedModel(
                [
                    {
                        "tool_calls": [
                            call(
                                "web-1",
                                "knowledge__research_knowledge",
                                {"query": "embedding", "max_results": 10, "workspace": "wrong"},
                            ),
                            call(
                                "web-2", "knowledge__web_search_and_index", {"query": "embedding"}
                            ),
                        ]
                    },
                    {
                        "tool_calls": [
                            call("find", "knowledge__search_knowledge", {"query": "embedding"})
                        ]
                    },
                    {"content": "Embeddings represent meaning. [S1]"},
                ]
            )
            runner = AgentRunner(AgentSettings(), model, connector)
            result = await runner.run([{"role": "user", "content": "Computer"}], "demo", "local")
            assert web.calls == [3]
            assert len(result.tools) == 4
            assert result.sources[0]["type"] == "web"
            assert result.sources[0]["workspace"] == "local"
            assert result.sources[0]["url"] == "https://example.org/paper"
            assert result.answer.startswith("Embeddings represent meaning. [1]")
            assert "https://example.org/paper" in result.answer
            tool_messages = [m for m in model.calls[1][0] if m["role"] == "tool"]
            assert "Web search budget exhausted" in tool_messages[-1]["content"]


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("knowledge__web_search_and_index", {"query": 42}),
        ("knowledge__web_search_and_index", {"query": "embedding", "max_results": 0}),
        ("knowledge__research_knowledge", {"query": 42}),
        ("knowledge__research_knowledge", {"query": "embedding", "max_results": "2"}),
    ],
)
async def test_rejected_web_call_does_not_spend_search_quota(minimal, store, name, arguments):
    class Web:
        calls = 0

        def search(self, query, max_results):
            self.calls += 1
            return [
                WebPage(
                    "https://example.org/page", "Embeddings", "snippet", "Semantic embedding " * 30
                )
            ]

    web = Web()
    async with (
        create_connected_server_and_client_session(
            create_server(OntologyService([minimal]))
        ) as owl,
        create_connected_server_and_client_session(
            create_knowledge_server(KnowledgeService(store, web_search=web))
        ) as knowledge,
    ):
        toolbox = MCPToolbox({"owl": owl, "knowledge": knowledge}, "demo", "default")
        await toolbox.discover()

        @asynccontextmanager
        async def connector(*args):
            yield toolbox

        model = ScriptedModel(
            [
                {
                    "tool_calls": [
                        {
                            "id": "bad",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        },
                        {
                            "id": "valid",
                            "function": {
                                "name": "knowledge__web_search_and_index",
                                "arguments": '{"query":"embedding"}',
                            },
                        },
                    ]
                },
                {"content": "Retrieved context. [S1]"},
            ]
        )
        result = await AgentRunner(AgentSettings(max_web_searches=2), model, connector).run(
            [{"role": "user", "content": "Computer"}], "demo", "default"
        )
        assert web.calls == 2
        assert result.tools[1]["error_type"] == "invalid_arguments"
        assert result.tools[2]["error"] is False


async def test_malformed_tool_json_is_logged_and_consumes_attempt_budget(minimal, monkeypatch):
    async with owl_connection(minimal) as toolbox:
        rpc_names = []
        original = toolbox.sessions["owl"].call_tool

        async def record(name, *args, **kwargs):
            rpc_names.append(name)
            return await original(name, *args, **kwargs)

        monkeypatch.setattr(toolbox.sessions["owl"], "call_tool", record)

        @asynccontextmanager
        async def connector(*args):
            yield toolbox

        model = ScriptedModel(
            [
                {
                    "tool_calls": [
                        {
                            "id": "bad",
                            "function": {"name": "owl__get_entity", "arguments": '{"iri":'},
                        },
                        {
                            "id": "blocked",
                            "function": {
                                "name": "owl__get_entity",
                                "arguments": '{"iri":"https://example.org/demo/Computer"}',
                            },
                        },
                    ]
                },
                {"content": "Computer is hardware. [S1]"},
            ]
        )
        settings = AgentSettings(max_tool_calls=1)
        result = await AgentRunner(settings, model, connector).run(
            [{"role": "user", "content": "Computer"}], "demo", "default"
        )
        assert rpc_names == []
        assert result.tools[0]["error_type"] == "invalid_arguments"
        assert result.tools[1]["error_type"] == "tool_budget"


def test_clean_answer_keeps_internal_provenance_and_hides_metadata():
    version = "sha256:" + "a" * 64
    sources = [
        {
            "id": "S1",
            "type": "pdf",
            "title": "A paper",
            "url": "https://example.org/paper",
            "version": version,
            "page": 2,
            "document_id": "internal-document",
        }
    ]
    draft = "Use local embeddings. [S1] [S999]\n\nSources:\n[S1] " + version
    answer, retained = finish_answer(draft, sources, include_sources=False)
    assert answer == "Use local embeddings."
    assert retained == sources and retained[0]["version"] == version
    cited, retained = finish_answer("Use local embeddings. [S1]", sources, include_sources=True)
    assert "[1]" in cited and "1. [A paper]" in cited and "page 2" in cited
    assert "[S1]" not in cited
    assert version not in cited and "internal-document" not in cited
    same_page = {**sources[0], "id": "S3"}
    cited, retained = finish_answer("A claim. [S1] [S3]", [sources[0], same_page])
    assert cited.startswith("A claim. [1]\n")
    assert cited.count("1. [A paper]") == 1 and "2. " not in cited
    assert len(retained) == 2
    unicode_cited, _ = finish_answer("A claim. 【S1】", sources)
    assert unicode_cited.startswith("A claim. [1]") and "【" not in unicode_cited
    shortened, _ = finish_answer(
        "Summary. [S1]\n```mermaid\nflowchart TD\nA -->", sources, truncated=True
    )
    assert "length limit" in shortened and "Sources:" in shortened
    assert "```" not in shortened and "flowchart" not in shortened


async def test_model_length_limit_is_reported(minimal):
    async with owl_connection(minimal) as toolbox:

        @asynccontextmanager
        async def connector(settings, ontology_id, workspace):
            yield toolbox

        model = ScriptedModel(
            [
                {
                    "tool_calls": [
                        {
                            "id": "inspect",
                            "function": {
                                "name": "owl__get_entity",
                                "arguments": '{"iri":"https://example.org/demo/Computer"}',
                            },
                        }
                    ]
                },
                {"content": "Partial answer. [S1]", "finish_reason": "length"},
            ]
        )
        runner = AgentRunner(AgentSettings(), model, connector)
        result = await runner.run([{"role": "user", "content": "Computer"}], "demo", "default")
        assert result.finish_reason == "length"
        assert "length limit" in result.answer


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Design a PDF RAG architecture", True),
        ("Design it and cite sources", True),
        ("Объясни и добавь ссылки на источники", True),
        ("Объясни без ссылок и источников", False),
        ("Explain without sources", False),
    ],
)
def test_readable_citations_default_to_enabled(question, expected):
    assert wants_sources(question) is expected
