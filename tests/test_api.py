import json

import pytest
from fastapi.testclient import TestClient

from motor.server import app, DEFAULT_MODEL

MSG = [{"role": "user", "content": "Di hola en una palabra."}]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_models_y_health(client):
    assert client.get("/health").json()["status"] == "ok"
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert DEFAULT_MODEL in ids


def test_chat(client):
    r = client.post("/v1/chat/completions", json={"model": DEFAULT_MODEL, "messages": MSG,
                                                  "max_tokens": 16, "temperature": 0}).json()
    assert r["choices"][0]["message"]["content"]
    assert r["usage"]["completion_tokens"] > 0


def test_stream(client):
    with client.stream("POST", "/v1/chat/completions", json={
            "model": DEFAULT_MODEL, "messages": MSG, "max_tokens": 16, "stream": True}) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    text = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "") for l in lines[:-1])
    assert text


def test_modelo_inexistente(client):
    r = client.post("/v1/chat/completions", json={"model": "no/existe-xyz", "messages": MSG})
    assert r.status_code == 400


TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Obtiene el tiempo de una ciudad",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def test_tool_call(client):
    body = {"model": DEFAULT_MODEL, "tools": TOOLS, "temperature": 0, "max_tokens": 128,
            "messages": [{"role": "user", "content": "¿Qué tiempo hace en Madrid? Usa la herramienta."}]}
    r = client.post("/v1/chat/completions", json=body).json()["choices"][0]
    assert r["finish_reason"] == "tool_calls"
    tc = r["message"]["tool_calls"][0]
    assert tc["function"]["name"] == "get_weather"
    assert "city" in json.loads(tc["function"]["arguments"])
    # segunda vuelta: devolver el resultado de la herramienta
    body["messages"] += [r["message"], {"role": "tool", "tool_call_id": tc["id"], "content": "22°C soleado"}]
    r2 = client.post("/v1/chat/completions", json=body).json()["choices"][0]
    assert r2["message"]["content"] or r2["message"].get("tool_calls")
