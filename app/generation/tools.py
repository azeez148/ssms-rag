"""Vendor-neutral types for tool calling. Each LLMProvider translates these to
and from its own wire format, so the agent never sees a vendor's message shape."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema for the arguments


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class UserMessage:
    text: str


@dataclass(frozen=True)
class AssistantMessage:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    # The vendor's own message, sent back unchanged on the next turn. Some
    # models attach data that must survive the round trip (e.g. Claude's
    # thinking blocks), which the fields above would lose.
    raw: Any = None


@dataclass(frozen=True)
class ToolResultMessage:
    call: ToolCall
    content: str


Message = UserMessage | AssistantMessage | ToolResultMessage


def openai_style_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """The tool format shared by Chat Completions and Ollama's native API."""
    return [
        {
            "type": "function",
            "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
        }
        for tool in tools
    ]
