"""Motor de inferencia: carga modelos de Hugging Face con PyTorch y genera texto."""
from __future__ import annotations

import json
import re
import threading
import uuid
import time
from dataclasses import dataclass, field
from typing import Iterator

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


_TC = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Extrae bloques <tool_call>{json}</tool_call> (formato Hermes/Qwen) -> formato OpenAI."""
    calls = []
    for m in _TC.finditer(text):
        try:
            d = json.loads(m.group(1))
            calls.append({"id": f"call_{uuid.uuid4().hex[:20]}", "type": "function",
                          "function": {"name": d["name"],
                                       "arguments": json.dumps(d.get("arguments", {}), ensure_ascii=False)}})
        except (ValueError, KeyError):
            continue
    return (_TC.sub("", text).strip() if calls else text), calls


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class GenParams:
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    stop: list[str] = field(default_factory=list)


@dataclass
class LoadedModel:
    name: str
    model: object
    tokenizer: object
    device: str
    loaded_at: float
    lock: threading.Lock = field(default_factory=threading.Lock)  # una generación a la vez por modelo


class Engine:
    """Registro de modelos cargados + generación (bloqueante o en streaming)."""

    def __init__(self, device: str | None = None):
        self.device = device or pick_device()
        self.models: dict[str, LoadedModel] = {}
        self._reg_lock = threading.Lock()

    # -- gestión de modelos ------------------------------------------------
    def load(self, name: str) -> LoadedModel:
        with self._reg_lock:
            if name in self.models:
                return self.models[name]
            dtype = torch.float32 if self.device == "cpu" else torch.float16
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.device).eval()
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            lm = LoadedModel(name, model, tok, self.device, time.time())
            self.models[name] = lm
            return lm

    def unload(self, name: str) -> bool:
        with self._reg_lock:
            lm = self.models.pop(name, None)
        if lm is None:
            return False
        del lm
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
        return True

    def get(self, name: str) -> LoadedModel:
        return self.models.get(name) or self.load(name)

    # -- inferencia --------------------------------------------------------
    def _inputs(self, lm: LoadedModel, messages: list[dict], tools: list[dict] | None = None):
        text = lm.tokenizer.apply_chat_template(
            messages, tools=tools or None, tokenize=False, add_generation_prompt=True)
        return lm.tokenizer(text, return_tensors="pt").to(lm.device)

    def _kwargs(self, lm: LoadedModel, p: GenParams) -> dict:
        kw = dict(max_new_tokens=p.max_tokens, pad_token_id=lm.tokenizer.pad_token_id)
        if p.temperature and p.temperature > 0:
            kw.update(do_sample=True, temperature=p.temperature, top_p=p.top_p)
        else:
            kw.update(do_sample=False)
        if p.stop:
            kw.update(stop_strings=p.stop, tokenizer=lm.tokenizer)
        return kw

    def chat(self, name: str, messages: list[dict], p: GenParams, tools: list[dict] | None = None) -> dict:
        lm = self.get(name)
        inputs = self._inputs(lm, messages, tools)
        n_in = inputs["input_ids"].shape[1]
        with lm.lock, torch.inference_mode():
            out = lm.model.generate(**inputs, **self._kwargs(lm, p))
        new = out[0][n_in:]
        text = lm.tokenizer.decode(new, skip_special_tokens=True)
        for s in p.stop:
            if s in text:
                text = text.split(s)[0]
        finish = "length" if len(new) >= p.max_tokens else "stop"
        calls: list[dict] = []
        if tools:
            text, calls = parse_tool_calls(text)
            if calls:
                finish = "tool_calls"
        return {"text": text, "tool_calls": calls, "prompt_tokens": n_in, "completion_tokens": len(new), "finish_reason": finish}

    def chat_stream(self, name: str, messages: list[dict], p: GenParams) -> Iterator[str]:
        lm = self.get(name)
        inputs = self._inputs(lm, messages)
        streamer = TextIteratorStreamer(lm.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kw = dict(**inputs, **self._kwargs(lm, p), streamer=streamer)

        def run():
            with lm.lock, torch.inference_mode():
                lm.model.generate(**kw)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        for piece in streamer:
            if piece:
                yield piece
        t.join()
