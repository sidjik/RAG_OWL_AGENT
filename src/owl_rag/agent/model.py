"""Chat model adapter and typed tool-call responses."""

from typing import Protocol

import litellm
from pydantic import BaseModel, Field

from owl_rag.agent.settings import AgentSettings
from owl_rag.common.observability import observation, trace_content
from owl_rag.common.providers import proxy_options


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
    async def complete(self, messages: list[dict], tools: list[dict]) -> Turn: ...


class EmptyAssistantTurn(ValueError):
    """The provider returned neither visible text nor a tool call."""


class LiteLLMChat:
    def __init__(self, settings: AgentSettings):
        self.settings = settings
        self.options = proxy_options(
            settings.llm_base_url, settings.model, settings.llm_api_key, settings.call_timeout
        )

    async def complete(self, messages, tools) -> Turn:
        attempt_messages = messages
        for attempt in range(2):
            try:
                return await self._complete_once(attempt_messages, tools, attempt)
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

    async def _complete_once(self, messages, tools, attempt) -> Turn:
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
