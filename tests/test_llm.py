"""Runs the real Gemini SDK against a small local server. No key or internet needed."""

import json
import runpy
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from jobhunt import llm
from jobhunt.models import Draft, MatchDraft, ResearchDraft, Verdicts


class Answer(BaseModel):
    word: str


@pytest.fixture
def server(monkeypatch, tmp_path):
    state = {"status": 200, "reply": {}, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state["requests"].append((self.path, json.loads(body)))
            data = json.dumps(state["reply"]).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            data = json.dumps(state["reply"]).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{httpd.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield state
    httpd.shutdown()
    httpd.server_close()


def reply(text, **extra):
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, **extra}]}


def test_ask_returns_checked_data(server):
    server["reply"] = reply('{"word": "hello"}')
    assert llm.Gemini().ask("rules", "question", Answer).word == "hello"
    path, body = server["requests"][0]
    assert "test-model:generateContent" in path
    assert body["systemInstruction"]["parts"][0]["text"] == "rules"
    assert "tools" not in body


@pytest.mark.parametrize("schema", [MatchDraft, ResearchDraft, Draft, Verdicts])
def test_sdk_accepts_every_agent_schema(server, schema):
    server["reply"] = reply("{}")
    with pytest.raises(llm.LLMError, match="expected form"):
        llm.Gemini().ask("rules", "question", schema)
    assert server["requests"][0][1]["generationConfig"]


def test_search_returns_sources(server):
    server["reply"] = reply("Facts.", groundingMetadata={
        "webSearchQueries": ["q"],
        "groundingChunks": [{"web": {"uri": "https://example.com", "title": "Example"}}]})
    found = llm.Gemini().search("rules", "question")
    assert (found.text, found.sources, found.queries) == (
        "Facts.", [("Example", "https://example.com")], ["q"])
    assert "googleSearch" in server["requests"][0][1]["tools"][0]


def test_errors_are_clear_and_do_not_show_the_key(server):
    server["status"] = 404
    server["reply"] = {"error": {"code": 404, "message": "no", "status": "NOT_FOUND"}}
    with pytest.raises(llm.LLMError, match="test-model") as e:
        llm.Gemini().ask("rules", "question", Answer)
    assert "test-key" not in str(e.value)


def test_no_connection_is_a_clear_error(server, monkeypatch):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "http://127.0.0.1:1")
    with pytest.raises(llm.LLMError, match="Could not reach"):
        llm.Gemini().ask("rules", "question", Answer)


MODELS = {"models": [
    {"name": "models/gemini-x-flash", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/some-embedding", "supportedGenerationMethods": ["embedContent"]}]}


def test_model_list_command_works(server, capsys):
    """Runs the file the way `python -m jobhunt.llm` does."""
    server["reply"] = MODELS
    runpy.run_path(llm.__file__, run_name="__main__")
    assert capsys.readouterr().out.split() == ["gemini-x-flash"]


def test_model_list_error_is_clear(server):
    server["status"] = 403
    server["reply"] = {"error": {"code": 403, "message": "no", "status": "PERMISSION_DENIED"}}
    with pytest.raises(llm.LLMError, match="403"):
        llm.Gemini().models()
