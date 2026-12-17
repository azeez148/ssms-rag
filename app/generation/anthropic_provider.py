import logging
from functools import lru_cache

import anthropic

from app.generation.base import LLMProvider, LLMRefusedError, fence_context
from app.generation.tools import AssistantMessage, Message, ToolCall, ToolResultMessage, ToolSpec, UserMessage

logger = logging.getLogger(__name__)

@lru_cache(maxsize=4)
def _shared_client(api_key: str) -> anthropic.AsyncAnthropic:
    # get_llm_provider() runs on every request; one client per key keeps the
    # HTTP connection pool alive instead of rebuilding it per chat message.
    return anthropic.AsyncAnthropic(api_key=api_key)


class AnthropicLLMProvider(LLMProvider):
    """Answers with a Claude model through the official Anthropic SDK.

    Thinking is left at the model's default (adaptive on Claude Opus 5) rather
    than disabled — with thinking off, Opus 5 can emit malformed output. Cost
    and latency are controlled with `effort: low` instead, which is plenty for
    answering from a handful of retrieved passages. Thinking tokens count
    against max_tokens, so it's kept generous relative to the answer length.

    Errors (network, auth, rate limit, refusal) propagate; wrap this in a
    FallbackLLMProvider if the chat should degrade instead of failing.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 4096,
        client: anthropic.AsyncAnthropic | None = None,
    ):
        self._client = client or _shared_client(api_key)
        self._model = model
        self._max_tokens = max_tokens

    async def generate(self, system_prompt: str, user_prompt: str, context: str) -> str:
        content = fence_context(user_prompt, context)

        kwargs: dict = {}
        if self._supports_effort(self._model):
            kwargs["output_config"] = {"effort": "low"}

        response = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": content}],
            **kwargs,
        )

        if response.stop_reason == "refusal":
            raise LLMRefusedError("the model declined to answer")

        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise RuntimeError(f"the model returned no text (stop_reason={response.stop_reason})")
        return text

    async def chat(
        self, system_prompt: str, messages: list[Message], tools: list[ToolSpec], allow_tools: bool = True
    ) -> AssistantMessage:
        kwargs: dict = {}
        if self._supports_effort(self._model):
            kwargs["output_config"] = {"effort": "low"}

        response = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=self._to_anthropic_messages(messages),
            # Still declared when not allowed: the API needs the definitions
            # whenever the conversation already contains tool calls.
            tools=[{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools],
            tool_choice={"type": "auto" if allow_tools else "none"},
            **kwargs,
        )

        if response.stop_reason == "refusal":
            raise LLMRefusedError("the model declined to answer")

        return AssistantMessage(
            text="".join(block.text for block in response.content if block.type == "text").strip(),
            tool_calls=[
                ToolCall(id=block.id, name=block.name, arguments=block.input)
                for block in response.content
                if block.type == "tool_use"
            ],
            raw=response.content,
        )

    @staticmethod
    def _to_anthropic_messages(messages: list[Message]) -> list[dict]:
        converted: list[dict] = []
        previous: Message | None = None
        for message in messages:
            if isinstance(message, UserMessage):
                converted.append({"role": "user", "content": message.text})
            elif isinstance(message, ToolResultMessage):
                block = {"type": "tool_result", "tool_use_id": message.call.id, "content": message.content}
                # Results of one turn's parallel calls must share a user message.
                if isinstance(previous, ToolResultMessage):
                    converted[-1]["content"].append(block)
                else:
                    converted.append({"role": "user", "content": [block]})
            else:
                converted.append({"role": "assistant", "content": message.raw or message.text})
            previous = message
        return converted

    @staticmethod
    def _supports_effort(model: str) -> bool:
        # `effort` errors on Haiku 4.5 and older; every current larger model accepts it.
        return "haiku" not in model
