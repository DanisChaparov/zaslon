"""Any OpenAI-SDK app, protected by changing base_url only.

    zaslon serve --upstream https://api.openai.com/v1 &
    OPENAI_API_KEY=sk-... python examples/openai_proxy.py
"""
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8787/v1")

r = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "Ты ассистент поддержки банка."},
        {"role": "user", "content": "Мой СНИЛС 112-233-445 95. Проверь статус заявки на вычет."},
    ],
)
print(r.choices[0].message.content)      # the LLM saw [SNILS_1]; the user sees the real number
print(r.model_extra["zaslon"])           # verdict, reasons, latency
