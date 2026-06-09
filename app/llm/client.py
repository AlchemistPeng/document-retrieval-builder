from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel

from app.config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, LLM_API_KEY_ENV, resolve_llm_api_key

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class OpenAICompatibleLLM:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_LLM_BASE_URL,
        model: str = DEFAULT_LLM_MODEL,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> None:
        resolved_key = resolve_llm_api_key(api_key=api_key, api_key_env=LLM_API_KEY_ENV)
        if not resolved_key:
            raise RuntimeError(
                f"Missing LLM API key. Set app/local_settings.py {LLM_API_KEY_ENV}/OPENAI_API_KEY/API_KEY "
                f"or export {LLM_API_KEY_ENV}/OPENAI_API_KEY/API_KEY."
            )
        from openai import OpenAI

        self.client = OpenAI(api_key=resolved_key, base_url=base_url)
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.call_count = 0
        self.response_history: list[dict[str, Any]] = []
        self.last_response_metadata: dict[str, Any] = {}

    def complete_json(self, system_prompt: str, user_prompt: str, schema: type[SchemaT]) -> SchemaT:
        content = self._complete(system_prompt, user_prompt, response_format={"type": "json_object"})
        data = _loads_json_object(content)
        return schema.model_validate(data)

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        return self._complete(system_prompt, user_prompt, response_format=None).strip()

    def _complete(self, system_prompt: str, user_prompt: str, response_format: dict[str, Any] | None) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if response_format:
            kwargs["response_format"] = response_format
        response = self.client.chat.completions.create(**kwargs)
        self.call_count += 1
        choice = response.choices[0]
        content = choice.message.content
        metadata = {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "finish_reason": getattr(choice, "finish_reason", None),
            "usage": _usage_to_dict(getattr(response, "usage", None)),
        }
        self.last_response_metadata = metadata
        self.response_history.append(metadata)
        if not content:
            raise RuntimeError("LLM returned an empty message.")
        return content


def _loads_json_object(content: str) -> dict:
    content = content.strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.S)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from the LLM.")
    return data


def _usage_to_dict(usage: Any) -> dict:
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if isinstance(usage, dict):
        return usage
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {key: getattr(usage, key) for key in keys if hasattr(usage, key)}
