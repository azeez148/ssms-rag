from abc import ABC, abstractmethod

from app.generation.tools import AssistantMessage, Message, ToolSpec


class LLMRefusedError(RuntimeError):
    """The model declined to answer (a refusal or content-filter stop)."""


class ToolCallingNotSupportedError(RuntimeError):
    """The configured provider can't let a model choose tools."""


class LLMProvider(ABC):
    @abstractmethod
    async def generate(self, system_prompt: str, user_prompt: str, context: str) -> str:
        ...

    async def chat(
        self, system_prompt: str, messages: list[Message], tools: list[ToolSpec], allow_tools: bool = True
    ) -> AssistantMessage:
        """One turn of a tool-calling conversation: the model either asks for
        tools (`tool_calls`) or replies (`text`). `allow_tools=False` makes it
        reply in text. Optional, since the offline providers have no model to
        make that choice."""
        raise ToolCallingNotSupportedError(f"{type(self).__name__} does not support tool calling")


def fence_context(user_prompt: str, context: str) -> str:
    """The retrieved context is untrusted data, so it's fenced off from the
    question instead of being concatenated into the instructions."""
    if context.strip():
        return f"<context>\n{context}\n</context>\n\n{user_prompt}"
    return user_prompt
