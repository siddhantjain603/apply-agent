"""Groq client that returns JSON. Same client as resume-guard."""

import os

DEFAULT_MODEL = "openai/gpt-oss-120b"


class GroqJson:
    """Reads GROQ_API_KEY and GROQ_MODEL from the environment."""

    def __init__(self, model: str | None = None, timeout: float = 60.0) -> None:
        self.model = model or os.getenv("GROQ_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        # gpt-oss spends completion tokens on reasoning, which can leave the reply empty.
        self.options = (
            {"reasoning_effort": "low"} if self.model.startswith("openai/gpt-oss") else {}
        )
        self._client = None

    def generate_json(self, system: str, user: str, schema: dict) -> tuple[str, str]:
        from groq import BadRequestError, Groq

        if self._client is None:
            self._client = Groq(timeout=self.timeout, max_retries=0)

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        strict = {
            "type": "json_schema",
            "json_schema": {"name": "result", "strict": True, "schema": schema},
        }

        try:
            return self._call(messages, strict), "json_schema"
        except BadRequestError:
            # The model or schema was refused. Plain JSON mode needs the schema in the prompt.
            hint = f"Return only JSON that matches this JSON schema:\n{schema}"
            messages[0]["content"] += "\n\n" + hint
            return self._call(messages, {"type": "json_object"}), "json_object"

    def _call(self, messages: list[dict], response_format: dict) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
            max_completion_tokens=4096,
            response_format=response_format,
            **self.options,
        )

        return response.choices[0].message.content or ""
