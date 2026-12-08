"""Exercise the actual HTTP transports without calling paid providers."""

import asyncio
import secrets
import socket
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, Request

from owl_rag.agent.api import create_app
from owl_rag.agent.settings import AgentSettings
from owl_rag.common.providers import LiteLLMEncoder, LiteLLMGenerator
from owl_rag.knowledge.server import create_server as knowledge_server
from owl_rag.knowledge.service import KnowledgeService
from owl_rag.ontology.server import create_server as owl_server
from owl_rag.ontology.service import OntologyService


@asynccontextmanager
async def serve(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="on"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if task.done():
                        await task
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            async with asyncio.timeout(10):
                await task


async def test_agent_api_to_http_mcp_and_model(minimal, store):
    test_key = secrets.token_urlsafe(24)
    provider = FastAPI()
    calls = []
    embedding_calls = []

    @provider.post("/v1/chat/completions")
    async def complete(request: Request):
        body = await request.json()
        calls.append(body)
        assert body["model"] == "chat"
        assert request.headers["Authorization"] == f"Bearer {test_key}"
        assert "num_retries" not in body  # Client retries must not override proxy policy.
        if body["messages"][0]["content"] == "Generate a passage":
            content = "A hypothetical passage for retrieval."
        else:
            assert any(
                "Initial document research" in str(m.get("content")) for m in body["messages"]
            )
            if not any(m["role"] == "tool" for m in body["messages"]):
                return {
                    "id": "chatcmpl-tools",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "chat",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "inspect",
                                        "type": "function",
                                        "function": {
                                            "name": "owl__get_entity",
                                            "arguments": '{"iri":"https://example.org/demo/Computer"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                }
            content = "Computer subclasses Hardware. [S1]"
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "chat",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    @provider.post("/v1/embeddings")
    async def embeddings(request: Request):
        body = await request.json()
        embedding_calls.append(body)
        assert request.headers["Authorization"] == f"Bearer {test_key}"
        assert body["model"] == "embeddings" and body["input"] == ["a", "b"]
        # Match native Ollama's parameter restrictions, including SDK-added defaults.
        assert "encoding_format" not in body
        return {
            "object": "list",
            "model": "embeddings",
            "data": [
                {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
                {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
            ],
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
        }

    owl = owl_server(OntologyService([minimal])).streamable_http_app()
    knowledge = knowledge_server(KnowledgeService(store)).streamable_http_app()
    async with serve(owl) as owl_url, serve(knowledge) as knowledge_url, serve(provider) as llm_url:
        generator = LiteLLMGenerator(llm_url + "/v1", "chat", test_key)
        assert await asyncio.to_thread(generator.generate, "Generate a passage", "q") == (
            "A hypothetical passage for retrieval."
        )
        encoder = LiteLLMEncoder(llm_url + "/v1", "embeddings", test_key)
        vectors = await asyncio.to_thread(encoder.encode, ["a", "b"])
        assert vectors.tolist() == [[1.0, 0.0], [0.0, 1.0]]
        assert len(embedding_calls) == 1
        settings = AgentSettings(
            owl_url=owl_url + "/mcp",
            knowledge_url=knowledge_url + "/mcp",
            llm_base_url=llm_url + "/v1",
            llm_api_key=test_key,
            api_key=test_key,
        )
        async with serve(create_app(settings)) as agent_url:
            async with httpx.AsyncClient(base_url=agent_url, timeout=20) as client:
                assert (await client.get("/health/ready")).status_code == 200
                client.headers["Authorization"] = f"Bearer {test_key}"
                response = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "owl-agent",
                        "messages": [{"role": "user", "content": "Computer"}],
                    },
                )
                assert response.status_code == 200
                payload = response.json()
                assert payload["sources"][0]["source"]["version"] == minimal.source.version
                assert "Hardware" in payload["choices"][0]["message"]["content"]
                assert (
                    len(calls) == 3
                )  # One sync generation, one tool-selection and one answer call.
