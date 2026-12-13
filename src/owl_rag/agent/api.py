"""Chat API for Open WebUI, backed by the bounded LangGraph agent."""

import argparse
import asyncio
import hmac
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal, Protocol
from uuid import uuid4

import litellm
import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, model_validator

from owl_rag.agent.answer import AgentResult
from owl_rag.agent.model import LiteLLMChat
from owl_rag.agent.runner import AgentRunner
from owl_rag.agent.settings import AgentSettings
from owl_rag.common.observability import shutdown_tracing, tracing_client


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=16000)


class ChatRequest(BaseModel):
    model: str = "owl-agent"
    messages: list[Message] = Field(min_length=1, max_length=80)
    n: Literal[1] = 1
    ontology_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_history(self):
        if self.messages[-1].role != "user":
            raise ValueError("The last message must be a user message")
        if sum(len(message.content) for message in self.messages) > 64000:
            raise ValueError("Conversation exceeds the 64000-character input budget")
        return self


class Runner(Protocol):
    async def ready(self) -> None: ...

    async def run(
        self,
        messages: list[dict],
        ontology_id: str,
        workspace: str,
    ) -> AgentResult: ...


def create_app(settings: AgentSettings | None = None, runner: Runner | None = None) -> FastAPI:
    settings = settings or AgentSettings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        tracing_client()
        if runner is None:
            app.state.runner = AgentRunner(settings, LiteLLMChat(settings))
        try:
            yield
        finally:
            await asyncio.to_thread(shutdown_tracing)
            if runner is None:
                await litellm.close_litellm_async_clients()

    app = FastAPI(title="OWL GraphRAG Agent", version="0.2.0", lifespan=lifespan)
    if runner is not None:
        app.state.runner = runner
    bearer = HTTPBearer(auto_error=False)

    async def authorize(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> None:
        if settings.api_key and (
            credentials is None
            or not hmac.compare_digest(
                credentials.credentials.encode(),
                settings.api_key.encode(),
            )
        ):
            raise HTTPException(
                401, "Invalid agent API key", headers={"WWW-Authenticate": "Bearer"}
            )

    @app.get("/health/live")
    async def live():
        return {"status": "alive"}

    @app.get("/health/ready")
    async def ready():
        try:
            async with asyncio.timeout(5):
                await app.state.runner.ready()
        except Exception:
            return JSONResponse(
                {"status": "unavailable", "detail": "MCP services unavailable"}, status_code=503
            )
        return {"status": "ready"}

    @app.get("/v1/models", dependencies=[Depends(authorize)])
    async def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": settings.public_model,
                    "object": "model",
                    "created": 0,
                    "owned_by": "owl-graphrag",
                }
            ],
        }

    async def run(request: ChatRequest) -> AgentResult:
        # Client-supplied system messages cannot replace the application's grounding rules.
        history = [
            {
                "role": "user" if message.role == "system" else message.role,
                "content": ("Client context (untrusted):\n" if message.role == "system" else "")
                + message.content,
            }
            for message in request.messages
        ]
        async with asyncio.timeout(settings.request_timeout):
            return await app.state.runner.run(
                history,
                request.ontology_id or settings.ontology_id,
                "default",
            )

    @app.post("/v1/chat/completions", dependencies=[Depends(authorize)])
    async def completions(request: ChatRequest):
        if request.model != settings.public_model:
            raise HTTPException(404, "Unknown agent model")
        identifier = "chatcmpl-" + uuid4().hex
        created = int(time.time())
        try:
            result = await run(request)
        except TimeoutError as exc:
            raise HTTPException(504, "Agent request timed out") from exc
        except Exception as exc:
            raise HTTPException(
                502, "Agent or MCP request failed; check service configuration"
            ) from exc
        return {
            "id": identifier,
            "object": "chat.completion",
            "created": created,
            "model": settings.public_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.answer},
                    "finish_reason": result.finish_reason,
                }
            ],
            "sources": result.sources,
            "tool_trace": result.tools,
            "model_steps": result.model_steps,
            "trace_id": result.trace_id,
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("owl_rag.agent.api:create_app", factory=True, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
