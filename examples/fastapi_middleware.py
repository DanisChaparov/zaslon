"""Protect your own chat endpoint without the gateway: scan the message,
pseudonymise PII, call any LLM, restore PII in the answer.

    uvicorn examples.fastapi_middleware:app
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from zaslon import Guard, Vault

app = FastAPI()
guard = Guard()


class Msg(BaseModel):
    text: str


def call_llm(prompt: str) -> str:            # replace with GigaChat / YandexGPT / vLLM
    return f"Получил ваш запрос: {prompt}"


@app.post("/chat")
def chat(m: Msg):
    vault = Vault()
    v = guard.scan_input(m.text, vault=vault)
    if not v.allowed:
        raise HTTPException(400, {"error": "blocked", "reasons": v.reasons})
    answer = call_llm(v.text)
    out = guard.check_output(answer, vault)
    if not out.allowed:
        raise HTTPException(502, {"error": "unsafe answer", "reasons": out.reasons})
    return {"answer": out.text}
