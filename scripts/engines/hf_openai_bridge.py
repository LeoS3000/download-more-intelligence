"""Minimale OpenAI-kompatible SSE-Bridge für historische 2021-2022 HuggingFace-Modelle
(z. B. GPT-J-6B, OPT-6.7B, BLOOMZ-7B1) auf der Legacy-2K-Lane in Colab.

Startet einen lokalen FastAPI/Uvicorn-Server mit /v1/models und /v1/chat/completions.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from typing import Iterator


def create_app(model_id: str, dtype: str = "float16"):
    import torch
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    torch_dtype = getattr(torch, dtype, torch.float16)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()

    app = FastAPI()

    class ChatReq(BaseModel):
        model: str = model_id
        messages: list[dict[str, str]]
        max_tokens: int = 256
        temperature: float = 0.0
        stream: bool = False

    def format_messages(messages: list[dict[str, str]]) -> str:
        if getattr(tok, "chat_template", None):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        lines = []
        for m in messages:
            role = m.get("role", "user").capitalize()
            lines.append(f"{role}: {m.get('content', '')}")
        lines.append("Assistant:")
        return "\n\n".join(lines)

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [{"id": model_id, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatReq):
        prompt = format_messages(req.messages)
        max_ctx = getattr(model.config, "max_position_embeddings", None) or getattr(model.config, "n_positions", 2048)
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=max(256, max_ctx - req.max_tokens)).to(model.device)
        prompt_toks = int(inputs["input_ids"].shape[-1])
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        gen_kwargs = {
            **inputs,
            "max_new_tokens": req.max_tokens,
            "do_sample": req.temperature > 0,
            "pad_token_id": tok.pad_token_id,
        }
        if req.temperature > 0:
            gen_kwargs["temperature"] = req.temperature

        if not req.stream:
            with torch.no_grad():
                out = model.generate(**gen_kwargs)
            new_ids = out[0][prompt_toks:]
            text = tok.decode(new_ids, skip_special_tokens=True)
            return {
                "id": cid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_toks, "completion_tokens": len(new_ids), "total_tokens": prompt_toks + len(new_ids)},
            }

        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs["streamer"] = streamer
        thread = threading.Thread(target=lambda: model.generate(**gen_kwargs), daemon=True)
        thread.start()

        def event_stream() -> Iterator[str]:
            comp_chars = 0
            for piece in streamer:
                comp_chars += len(piece)
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            done = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_toks, "completion_tokens": max(1, comp_chars // 4)},
            }
            yield f"data: {json.dumps(done)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def main() -> None:
    import uvicorn

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--dtype", default="float16")
    args = p.parse_args()
    app = create_app(args.model, dtype=args.dtype)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
