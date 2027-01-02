"""The only file that talks to Gemini."""

import importlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
DEFAULT_MODEL = "gemini-flash-latest"
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """A Gemini call failed. The message is safe to show."""


@dataclass
class SearchResult:
    text: str
    sources: list[tuple[str, str]] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)


class LLM(Protocol):
    def ask(self, system: str, user: str, schema: type[T]) -> T: ...

    def search(self, system: str, user: str) -> SearchResult: ...


def _network_errors() -> tuple[type[Exception], ...]:
    """The SDK uses httpx2 or httpx, depending on what is installed."""
    found = []
    for name in ("httpx2", "httpx"):
        try:
            found.append(importlib.import_module(name).HTTPError)
        except ImportError:
            pass
    return tuple(found)


class Gemini:
    def __init__(self) -> None:
        load_dotenv(ENV_FILE)
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise LLMError("No Gemini key found. Copy .env.example to .env and set GEMINI_API_KEY.")
        from google import genai
        from google.genai import types

        self._types = types
        self.model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
        self._client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                timeout=120_000,  # milliseconds
                retry_options=types.HttpRetryOptions(attempts=3),
            ),
        )

    def _guard(self, work):
        """Run a request and turn known failures into clear messages."""
        from google.genai import errors

        try:
            return work()
        except errors.APIError as e:
            hint = {
                400: "The request or the API key was not accepted.",
                401: "The API key was not accepted.",
                403: "This API key may not use this model.",
                404: f"The model '{self.model}' was not found. Set GEMINI_MODEL in .env "
                "(list names with: python -m jobhunt.llm).",
                429: "The rate limit or quota was reached. Wait a little and try again.",
            }.get(e.code, "Gemini had a problem. Try again.")
            raise LLMError(f"{hint} (code {e.code})") from e
        except _network_errors() as e:
            raise LLMError("Could not reach Gemini. Check the connection and try again.") from e

    def _call(self, user: str, **config):
        return self._guard(lambda: self._client.models.generate_content(
            model=self.model, contents=user, config=self._types.GenerateContentConfig(**config)
        ))

    def models(self) -> list[str]:
        """Names of the models this key can use for text."""
        return self._guard(lambda: [
            m.name.removeprefix("models/") for m in self._client.models.list()
            if "generateContent" in (m.supported_actions or [])
        ])

    def ask(self, system: str, user: str, schema: type[T]) -> T:
        reply = self._call(
            user,
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
        )
        try:
            return schema.model_validate_json(reply.text or "")
        except ValidationError as e:
            raise LLMError("Gemini's answer was empty or not in the expected form. Try again.") from e

    def search(self, system: str, user: str) -> SearchResult:
        t = self._types
        reply = self._call(
            user, system_instruction=system, tools=[t.Tool(google_search=t.GoogleSearch())]
        )
        meta = reply.candidates[0].grounding_metadata if reply.candidates else None
        chunks = (meta.grounding_chunks or []) if meta else []
        return SearchResult(
            text=reply.text or "",
            sources=[(c.web.title or c.web.uri, c.web.uri) for c in chunks if c.web and c.web.uri],
            queries=list(meta.web_search_queries or []) if meta else [],
        )


if __name__ == "__main__":  # python -m jobhunt.llm
    try:
        # Keep the client in a variable: the SDK closes it as soon as nothing refers to it.
        gemini = Gemini()
        print("\n".join(gemini.models()))
    except LLMError as e:
        raise SystemExit(str(e))
