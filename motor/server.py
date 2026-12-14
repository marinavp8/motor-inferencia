"""API compatible con OpenAI (/v1/chat/completions, /v1/models) para usar desde OpenCode."""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from .engine import Engine, GenParams

DEFAULT_MODEL = os.environ.get("MOTOR_MODEL", "Qwen/Qwen2.5-3B-Instruct")
PRELOAD = os.environ.get("MOTOR_PRELOAD", "1") == "1"

engine = Engine()


@asynccontextmanager
async def lifespan(_app):
    if PRELOAD:
        engine.load(DEFAULT_MODEL)
    yield


app = FastAPI(title="Motor de inferencia", lifespan=lifespan)


class Msg(BaseModel):
    role: str
    content: str | list | None = ""
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    def flat(self) -> dict:
        c = self.content
        if isinstance(c, list):  # partes tipo OpenAI: [{"type":"text","text":...}]
            c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
        d = {"role": self.role, "content": c or ""}
        if self.tool_calls:  # la plantilla de Qwen espera arguments como dict
            tcs = []
            for tc in self.tool_calls:
                f = dict(tc.get("function", {}))
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"] or "{}")
                    except ValueError:
                        f["arguments"] = {}
                tcs.append({**tc, "function": f})
            d["tool_calls"] = tcs
        if self.name:
            d["name"] = self.name
        return d


class ChatReq(BaseModel):
    model: str = DEFAULT_MODEL
    messages: list[Msg]
    max_tokens: int | None = 512
    temperature: float | None = 0.7
    top_p: float | None = 0.95
    stop: str | list[str] | None = None
    stream: bool = False
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None

    def params(self) -> GenParams:
        stop = [self.stop] if isinstance(self.stop, str) else (self.stop or [])
        return GenParams(self.max_tokens or 512, self.temperature or 0.0, self.top_p or 1.0, stop)


class LoadReq(BaseModel):
    model: str


@app.get("/health")
def health():
    return {"status": "ok", "device": engine.device, "models": list(engine.models)}


@app.get("/v1/models")
def models():
    now = int(time.time())
    return {"object": "list", "data": [
        {"id": n, "object": "model", "created": int(m.loaded_at or now), "owned_by": "local"}
        for n, m in engine.models.items()]}


@app.post("/v1/models/load")
def load(req: LoadReq):
    try:
        engine.load(req.model)
    except Exception as e:
        raise HTTPException(400, f"No se pudo cargar {req.model}: {e}")
    return {"loaded": req.model}


@app.delete("/v1/models/{name:path}")
def unload(name: str):
    if not engine.unload(name):
        raise HTTPException(404, "modelo no cargado")
    return {"unloaded": name}


@app.post("/v1/chat/completions")
def chat(req: ChatReq):
    msgs = [m.flat() for m in req.messages]
    p = req.params()
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
    try:
        engine.get(req.model)
    except Exception as e:
        raise HTTPException(400, f"Modelo no disponible {req.model}: {e}")

    def chunk(delta: dict, finish=None):
        return "data: " + json.dumps({
            "id": cid, "object": "chat.completion.chunk", "created": created, "model": req.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"

    tools = None if req.tool_choice == "none" else req.tools

    if req.stream and tools:  # con herramientas hay que ver la salida completa para detectar <tool_call>
        r = engine.chat(req.model, msgs, p, tools)

        def gen_tools():
            yield chunk({"role": "assistant", "content": ""})
            if r["text"]:
                yield chunk({"content": r["text"]})
            if r["tool_calls"]:
                yield chunk({"tool_calls": [{"index": i, **tc} for i, tc in enumerate(r["tool_calls"])]})
            yield chunk({}, r["finish_reason"])
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen_tools(), media_type="text/event-stream")

    if req.stream:
        def gen():
            yield chunk({"role": "assistant", "content": ""})
            for piece in engine.chat_stream(req.model, msgs, p):
                yield chunk({"content": piece})
            yield chunk({}, "stop")
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    r = engine.chat(req.model, msgs, p, tools)
    msg = {"role": "assistant", "content": r["text"] or None}
    if r["tool_calls"]:
        msg["tool_calls"] = r["tool_calls"]
    return JSONResponse({
        "id": cid, "object": "chat.completion", "created": created, "model": req.model,
        "choices": [{"index": 0, "message": msg,
                     "finish_reason": r["finish_reason"]}],
        "usage": {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                  "total_tokens": r["prompt_tokens"] + r["completion_tokens"]}})
