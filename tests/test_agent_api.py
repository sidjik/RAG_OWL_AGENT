import asyncio
import json

import httpx

from owl_rag.agent.api import create_app
from owl_rag.agent.runner import AgentResult
from owl_rag.agent.settings import AgentSettings


class Runner:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.finish_reason = "stop"

    async def ready(self):
        if self.fail:
            raise RuntimeError("sensitive upstream detail")

    async def run(self, messages, ontology_id, workspace, temperature=None):
        if self.fail:
            raise RuntimeError("sensitive upstream detail")
        self.calls.append((messages, ontology_id, workspace))
        return AgentResult(
            answer="An answer [S1]",
            sources=[{"id": "S1", "type": "ontology"}],
            tools=[{"tool": "owl__retrieve_context"}],
            model_steps=1,
            finish_reason=self.finish_reason,
            trace_id="1" * 32,
        )


async def test_length_finish_reason_in_json_and_sse():
    runner = Runner()
    runner.finish_reason = "length"
    app = create_app(AgentSettings(), runner)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        body = {"messages": [{"role": "user", "content": "Computer?"}]}
        response = await client.post("/v1/chat/completions", json=body)
        assert response.json()["choices"][0]["finish_reason"] == "length"
        response = await client.post("/v1/chat/completions", json={**body, "stream": True})
        frames = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert frames[-1]["choices"][0]["finish_reason"] == "length"


async def test_models_auth_scope_and_nonstream_response():
    runner = Runner()
    app = create_app(AgentSettings(api_key="test-key"), runner)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        assert (await client.get("/v1/models")).status_code == 401
        client.headers["Authorization"] = "Bearer test-key"
        assert (await client.get("/v1/models")).json()["data"][0]["id"] == "owl-agent"
        result = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "Client context"},
                    {"role": "user", "content": "Computer?"},
                ],
                "ontology_id": "selected",
                "workspace": "research",
            },
        )
        assert result.status_code == 200
        assert result.json()["choices"][0]["message"]["content"] == "An answer [S1]"
        assert result.json()["sources"][0]["id"] == "S1"
        assert result.json()["trace_id"] == "1" * 32
        history, ontology_id, workspace = runner.calls[0]
        assert history[0]["role"] == "user"
        assert ontology_id == "selected" and workspace == "research"


async def test_streaming_completion_and_sanitized_errors():
    runner = Runner()
    app = create_app(AgentSettings(), runner)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        body = {"messages": [{"role": "user", "content": "Computer?"}], "stream": True}
        response = await client.post("/v1/chat/completions", json=body)
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        assert frames[-1] == "[DONE]"
        events = [json.loads(frame) for frame in frames[:-1]]
        assert events[0]["choices"][0]["delta"]["role"] == "assistant"
        assert events[-1]["choices"][0]["finish_reason"] == "stop"
        assert events[-1]["sources"][0]["id"] == "S1"
        assert events[-1]["trace_id"] == "1" * 32
        runner.fail = True
        assert (await client.get("/health/ready")).status_code == 503
        response = await client.post("/v1/chat/completions", json=body)
        assert '"error"' in response.text and "sensitive upstream detail" not in response.text
        body["stream"] = False
        response = await client.post("/v1/chat/completions", json=body)
        assert response.status_code == 502 and "sensitive upstream detail" not in response.text


async def test_request_validation_before_runner_calls():
    runner = Runner()
    app = create_app(AgentSettings(), runner)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        for body in (
            {"messages": []},
            {"messages": [{"role": "assistant", "content": "no user message"}]},
            {"messages": [{"role": "user", "content": "x"}], "workspace": "../bad"},
            {"messages": [{"role": "user", "content": "x" * 16001}]},
        ):
            assert (await client.post("/v1/chat/completions", json=body)).status_code == 422
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "unknown",
                "messages": [{"role": "user", "content": "x"}],
            },
        )
        assert response.status_code == 404
        assert runner.calls == []


async def test_total_request_timeout():
    class SlowRunner(Runner):
        async def run(self, *args):
            await asyncio.sleep(10)

    app = create_app(AgentSettings(request_timeout=1), SlowRunner())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "x"}],
            },
        )
        assert response.status_code == 504
