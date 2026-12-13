"""MCP client adapter with tool discovery and request-specific scope binding."""

from contextlib import AsyncExitStack, asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import httpx
from jsonschema import Draft202012Validator
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from owl_rag.agent.settings import AgentSettings

ALLOWED_TOOLS = {
    "owl": {
        "list_ontologies",
        "list_classes",
        "get_entity",
        "get_relations",
        "search_entities",
        "retrieve_context",
    },
    "knowledge": {
        "search_knowledge",
        "hyde_search",
        "prepare_retrieval",
        "web_search_and_index",
        "research_knowledge",
    },
}


class ToolFailure(Exception):
    """A safe, client-visible tool error without provider details or credentials."""

    def __init__(self, message: str, code: str = "mcp_error"):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ToolSpec:
    server: str
    remote_name: str
    name: str
    description: str
    parameters: dict[str, Any]

    def definition(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class MCPToolbox:
    def __init__(self, sessions: dict[str, ClientSession], ontology_id: str, workspace: str):
        self.sessions = sessions
        self.ontology_id = ontology_id
        self.workspace = workspace
        self.specs: dict[str, ToolSpec] = {}

    async def discover(self) -> None:
        for server, session in self.sessions.items():
            cursor = None
            for _ in range(10):
                page = await session.list_tools(cursor=cursor)
                for tool in page.tools:
                    if tool.name not in ALLOWED_TOOLS[server]:
                        continue
                    parameters = deepcopy(tool.inputSchema)
                    bound = "ontology_id" if server == "owl" else "workspace"
                    parameters.get("properties", {}).pop(bound, None)
                    parameters["required"] = [
                        p for p in parameters.get("required", []) if p != bound
                    ]
                    name = f"{server}__{tool.name}"
                    self.specs[name] = ToolSpec(
                        server,
                        tool.name,
                        name,
                        tool.description or tool.name,
                        parameters,
                    )
                cursor = page.nextCursor
                if not cursor:
                    break
            else:
                raise ToolFailure("MCP tool discovery exceeded the pagination limit")
        if "owl__retrieve_context" not in self.specs:
            raise ToolFailure("The OWL MCP server does not expose retrieve_context")

    def validate_arguments(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate model arguments before preparation, quota reservation or an RPC."""
        if name not in self.specs:
            raise ToolFailure("Unknown or unavailable tool")
        spec = self.specs[name]
        arguments = deepcopy(arguments)
        # The model cannot change the ontology or document workspace chosen by the caller.
        arguments.pop("ontology_id", None)
        arguments.pop("workspace", None)
        # Validate against the very same schema sent to the model, before any RPC.
        error = next(Draft202012Validator(spec.parameters).iter_errors(arguments), None)
        if error is not None:
            path = ".".join(map(str, error.absolute_path)) or "arguments"
            if error.validator == "enum":
                detail = "Allowed values: " + ", ".join(map(str, error.validator_value))
            elif error.validator == "required":
                detail = "Required fields: " + ", ".join(error.validator_value)
            elif error.validator == "type":
                detail = f"Expected type: {error.validator_value}"
            else:
                detail = f"Does not satisfy the tool's {error.validator} constraint"
            raise ToolFailure(f"Invalid argument '{path}'. {detail}.", "invalid_arguments")
        return arguments

    async def call(self, name: str, arguments: dict[str, Any]) -> dict:
        arguments = self.validate_arguments(name, arguments)
        return await self._call_validated(name, arguments)

    async def _call_validated(self, name: str, arguments: dict[str, Any]) -> dict:
        """Call already-validated arguments after the runner reserves quotas."""
        spec = self.specs[name]
        if spec.server == "owl" and spec.remote_name != "list_ontologies":
            arguments["ontology_id"] = self.ontology_id
        elif spec.server == "knowledge":
            arguments["workspace"] = self.workspace
        try:
            result = await self.sessions[spec.server].call_tool(spec.remote_name, arguments)
        except Exception as exc:
            raise ToolFailure(
                "MCP transport failed; check the MCP server logs", "transport_error"
            ) from exc
        if result.isError:
            if (
                spec.server == "owl"
                and spec.remote_name == "get_entity"
                and any(
                    block.type == "text"
                    and block.text.startswith(
                        "Error executing tool get_entity: Named subject not found:"
                    )
                    for block in result.content
                )
            ):
                raise ToolFailure(
                    "Entity not found in the selected ontology. Use search_entities and copy "
                    "an exact returned IRI; do not abbreviate or invent it.",
                    "entity_not_found",
                )
            raise ToolFailure("MCP tool failed; check the MCP server configuration and logs")
        if not isinstance(result.structuredContent, dict):
            raise ToolFailure("MCP tool did not return structured JSON")
        return result.structuredContent


@asynccontextmanager
async def connect_toolbox(settings: AgentSettings, ontology_id: str, workspace: str):
    # Enter and exit SDK session contexts within the same request task.
    async with AsyncExitStack() as stack:
        sessions = {}
        for server, url in (("owl", settings.owl_url), ("knowledge", settings.knowledge_url)):
            if not url:
                continue
            client = await stack.enter_async_context(
                httpx.AsyncClient(timeout=settings.call_timeout)
            )
            read, write, _ = await stack.enter_async_context(
                streamable_http_client(url, http_client=client)
            )
            session = await stack.enter_async_context(
                ClientSession(
                    read,
                    write,
                    read_timeout_seconds=timedelta(seconds=settings.call_timeout),
                )
            )
            await session.initialize()
            sessions[server] = session
        toolbox = MCPToolbox(sessions, ontology_id, workspace)
        await toolbox.discover()
        yield toolbox
