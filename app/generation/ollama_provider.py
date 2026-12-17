from typing import Any

import httpx

from app.generation.base import LLMProvider, fence_context
from app.generation.openai_compatible_provider import _shared_client
from app.generation.tools import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
    openai_style_tools,
)


class OllamaLLMProvider(LLMProvider):
    """Answers with a locally served Ollama model (e.g. `qwen2.5:1.5b`) via
    Ollama's native `/api/chat` — free, offline, no API key.

    The native API is used instead of Ollama's OpenAI-compatible `/v1` because
    only it accepts `num_ctx`. Ollama's default context window can be smaller
    than system prompt + MAX_CONTEXT_TOKENS of retrieved passages + answer, and
    it silently truncates the prompt's start (the instructions) when that
    happens.

    Errors (Ollama not running, model not pulled, empty output) propagate;
    wrap this in a FallbackLLMProvider if the chat should degrade instead.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        num_ctx: int = 4096,
        timeout_seconds: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ):
        self._url = base_url.rstrip("/") + "/api/chat"
        self._model = model
        self._options = {"temperature": temperature, "num_predict": max_tokens, "num_ctx": num_ctx}
        self._client = client or _shared_client(timeout_seconds)

    async def generate(self, system_prompt: str, user_prompt: str, context: str) -> str:
        response = await self._client.post(
            self._url,
            json={
                "model": self._model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": fence_context(user_prompt, context)},
                ],
                "stream": False,
                "options": self._options,
            },
        )
        if response.status_code == 404:
            raise RuntimeError(f"Ollama has no model {self._model!r}; run `ollama pull {self._model}`")
        response.raise_for_status()

        body = response.json()
        text = (body.get("message", {}).get("content") or "").strip()
        if not text:
            raise RuntimeError(f"the model returned no text (done_reason={body.get('done_reason')})")
        return text

    async def chat(
        self, system_prompt: str, messages: list[Message], tools: list[ToolSpec], allow_tools: bool = True
    ) -> AssistantMessage:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "system", "content": system_prompt}, *map(self._to_ollama_message, messages)],
            "stream": False,
            "options": self._options,
        }
        # Ollama has no tool_choice; leaving the tools out is how to forbid them.
        if allow_tools:
            payload["tools"] = openai_style_tools(tools)

        response = await self._client.post(self._url, json=payload)
        if response.status_code == 404:
            raise RuntimeError(f"Ollama has no model {self._model!r}; run `ollama pull {self._model}`")
        response.raise_for_status()

        message = response.json()["message"]
        return AssistantMessage(
            text=(message.get("content") or "").strip(),
            tool_calls=[
                # Ollama matches results by tool name, so an id is optional.
                ToolCall(
                    id=call.get("id") or f"call_{position}",
                    name=call["function"]["name"],
                    arguments=call["function"].get("arguments") or {},
                )
                for position, call in enumerate(message.get("tool_calls") or [])
            ],
            raw=message,
        )

    @staticmethod
    def _to_ollama_message(message: Message) -> dict[str, Any]:
        if isinstance(message, UserMessage):
            return {"role": "user", "content": message.text}
        if isinstance(message, ToolResultMessage):
            return {"role": "tool", "tool_name": message.call.name, "content": message.content}
        return message.raw or {"role": "assistant", "content": message.text}
