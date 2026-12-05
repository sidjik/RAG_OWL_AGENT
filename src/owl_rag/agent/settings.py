"""Runtime limits and endpoints for the chat agent."""

import os

from pydantic import BaseModel, ConfigDict, Field

from owl_rag.common.models import SearchMode


class AgentSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str = "chat"
    public_model: str = "owl-agent"
    llm_base_url: str = "http://localhost:4000/v1"
    llm_api_key: str = ""
    api_key: str = ""
    owl_url: str = "http://localhost:8001/mcp"
    knowledge_url: str = "http://localhost:8002/mcp"
    ontology_id: str = "demo"
    retrieval_mode: SearchMode = "vector"
    max_steps: int = Field(default=16, ge=2, le=20)
    max_tool_calls: int = Field(default=28, ge=1, le=40)
    max_web_searches: int = Field(default=1, ge=0, le=3)
    max_web_pages: int = Field(default=3, ge=1, le=5)
    tool_chars: int = Field(default=16000, ge=2000, le=40000)
    total_tool_chars: int = Field(default=64000, ge=2000, le=160000)
    max_tokens: int = Field(default=4000, ge=100, le=8000)
    call_timeout: float = Field(default=60, ge=1, le=180)
    request_timeout: float = Field(default=360, ge=1, le=600)

    @classmethod
    def from_env(cls) -> "AgentSettings":
        proxy_key = os.getenv("LITELLM_API_KEY") or os.getenv("LITELLM_MASTER_KEY") or ""
        values = {
            "model": os.getenv("AGENT_MODEL", "chat"),
            "public_model": os.getenv("AGENT_PUBLIC_MODEL", "owl-agent"),
            "llm_base_url": os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1"),
            "llm_api_key": proxy_key,
            "api_key": os.getenv("AGENT_API_KEY") or proxy_key,
            "owl_url": os.getenv("OWL_MCP_URL", "http://localhost:8001/mcp"),
            "knowledge_url": os.getenv("KNOWLEDGE_MCP_URL", "http://localhost:8002/mcp"),
            "ontology_id": os.getenv("ONTOLOGY_ID", "demo"),
            "retrieval_mode": os.getenv("AGENT_RETRIEVAL_MODE", "vector"),
        }
        for name in (
            "max_steps",
            "max_tool_calls",
            "max_web_searches",
            "max_web_pages",
            "tool_chars",
            "total_tool_chars",
            "max_tokens",
            "call_timeout",
            "request_timeout",
        ):
            variable = "AGENT_" + name.upper()
            if variable in os.environ:
                values[name] = os.environ[variable]
        settings = cls.model_validate(values)
        return settings
