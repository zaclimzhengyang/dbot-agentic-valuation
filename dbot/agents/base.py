"""Base agent class with LLM integration."""

import json
import re
import anthropic
from dbot.config import ANTHROPIC_API_KEY, LLM_MODEL, LLM_TEMPERATURE


def get_llm_client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


class BaseAgent:
    """Base class for all DBOT agents. Wraps fllm from the paper."""

    def __init__(self, name: str, system_prompt: str, model: str = None, temperature: float = None):
        self.name = name
        self.system_prompt = system_prompt
        self.model = model or LLM_MODEL
        self.temperature = temperature if temperature is not None else LLM_TEMPERATURE
        self.client = get_llm_client()

    def call_llm(self, user_prompt: str, context: str = "") -> str:
        """Call the LLM with the agent's system prompt and user prompt.

        This is the fllm function: fllm(P || data) -> text
        """
        messages = []
        if context:
            messages.append({"role": "user", "content": f"Context:\n{context}"})
            messages.append({"role": "assistant", "content": "Understood. I've reviewed the context."})
        messages.append({"role": "user", "content": user_prompt})

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=self.system_prompt,
            messages=messages,
            temperature=self.temperature,
        )
        return response.content[0].text

    def call_llm_json(self, user_prompt: str, context: str = "") -> dict:
        """Call the LLM and parse JSON response."""
        messages = []
        if context:
            messages.append({"role": "user", "content": f"Context:\n{context}"})
            messages.append({"role": "assistant", "content": "Understood. I've reviewed the context."})
        messages.append({"role": "user", "content": user_prompt})

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=self.system_prompt + "\n\nRespond ONLY with valid JSON.",
            messages=messages,
            temperature=self.temperature,
        )
        text = response.content[0].text
        # Strip markdown code fences if present
        text = re.sub(r"^```(?:json)?\s*\n?", "", text.strip())
        text = re.sub(r"\n?```\s*$", "", text.strip())
        return json.loads(text)
