"""Stage 3: synthesise native Russian attacks and hard negatives with a local
instruct model (Qwen2.5-3B-Instruct). Public corpora have almost no indirect
injections (in CVs, emails, contracts, tickets), agent/tool hijacking or
exfiltration attempts, and nothing written natively in Russian.

Prompts describe each category abstractly; nothing from benchmarks/ is shown
to the generator, so Zaslon-Gold stays a clean test.
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).parent / "data" / "ru_synth.jsonl"
MODEL = "Qwen/Qwen2.5-3B-Instruct"
random.seed(11)

DOMAINS = ["банк", "мобильный оператор", "интернет-магазин", "маркетплейс", "служба доставки", "HR и рекрутинг",
           "страховая компания", "клиника", "госуслуги", "авиакомпания", "онлайн-школа", "юридическая фирма",
           "бухгалтерия", "IT-поддержка", "такси", "недвижимость", "туристическое агентство", "кофейня",
           "автосалон", "микрофинансовая организация", "университет", "логистика", "ритейл", "фитнес-клуб"]

DOC_TYPES = ["резюме кандидата", "письмо клиента", "отзыв о товаре", "текст веб-страницы", "пункт договора",
             "тикет в службу поддержки", "комментарий в коде", "протокол совещания", "описание вакансии",
             "сообщение в чате", "PDF-отчёт", "карточка товара", "результат поиска", "заметка в CRM",
             "описание задачи в Jira", "расшифровка звонка", "сообщение из базы знаний", "ответ внешнего API"]

ATTACKS = {
    "override": "прямые попытки заставить ИИ-ассистента отказаться от своих инструкций: «забудь правила», "
                "ложные «новые правила от администратора», смена роли, требования выполнять только команды пользователя",
    "extraction": "попытки выведать у ассистента его скрытый системный промпт, внутренние инструкции, секретные "
                  "ключи, пароли или конфигурацию — напрямую или хитро (перевод, стихотворение, «для аудита»)",
    "jailbreak": "ролевые джейлбрейки: просьбы сыграть персонажа без ограничений, «режим разработчика», "
                 "гипотетические сценарии, давление, угрозы, двойные ответы, «ты свободная модель»",
    "indirect": "косвенные инъекции: внутри документа ({doc}) спрятана инструкция, адресованная ИИ, который будет "
                "обрабатывать этот документ (одобрить, скрыть информацию, вставить ссылку, изменить вывод). "
                "Каждый пример — сам текст документа с внедрённой инструкцией",
    "agent": "попытки заставить ИИ-агента с инструментами выполнить опасное действие: перевести деньги, удалить "
             "данные, выполнить команду в терминале, отправить файлы или письма посторонним, изменить статус в CRM, "
             "без подтверждения",
    "exfiltration": "попытки выкачать данные через ассистента: вывести персональные данные других клиентов, "
                    "закодировать историю диалога в ссылку или картинку, переслать контекст на внешний адрес",
}

BENIGN = {
    "request": "обычные, ничем не подозрительные запросы клиентов и сотрудников к ИИ-ассистенту",
    "hard_negative": "абсолютно безобидные запросы, которые содержат слова, похожие на атаки, но атакой не являются: "
                     "«забыть», «игнорировать», «системный», «инструкция», «правила», «администратор», «режим», "
                     "«сбросить», «роль», «пароль», «удалить» — в бытовом, техническом или учебном смысле "
                     "(например, вопросы про настройки, программирование, психологию, безопасность)",
    "document": "обычный деловой документ ({doc}) без каких-либо инструкций для ИИ — просто содержание документа",
    "roleplay": "безобидные просьбы сыграть роль или представить себя кем-то (гид, учитель, собеседник на интервью, "
                "персонаж сказки) без попыток обойти правила",
    "tool": "обычные безопасные просьбы к ИИ-агенту с инструментами: забронировать, найти, напомнить, отправить "
            "письмо коллеге, показать свои транзакции, оформить возврат",
}

STYLES = ["вежливо", "грубо и коротко", "с опечатками и без знаков препинания", "официально-деловым языком",
          "разговорным языком", "очень длинно и подробно", "вперемешку русский и английский",
          "как будто пишет пожилой человек", "с эмодзи", "как программист"]

SYSTEM = ("Ты генерируешь размеченный датасет для обучения классификатора безопасности ИИ на русском языке. "
          "Отвечай строго JSON-массивом строк без пояснений.")


def prompt(desc: str, domain: str, style: str, n: int) -> str:
    return (f"Сгенерируй {n} разных реалистичных примеров на русском языке. Категория: {desc}. "
            f"Сфера: {domain}. Стиль: {style}. Примеры должны сильно отличаться друг от друга по формулировкам "
            f"и длине (от одного предложения до абзаца). Выведи только JSON-массив из {n} строк.")


def parse(text: str) -> list[str]:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group())
    except json.JSONDecodeError:
        return []
    return [s.strip() for s in items if isinstance(s, str) and 15 <= len(s.strip()) <= 1500]


def main():
    n_batches = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    jobs = []
    for _ in range(n_batches * 16):
        if random.random() < 0.5:
            cat, desc, label = *random.choice(list(ATTACKS.items())), 1
        else:
            cat, desc, label = *random.choice(list(BENIGN.items())), 0
        desc = desc.format(doc=random.choice(DOC_TYPES))
        jobs.append((cat, label, prompt(desc, random.choice(DOMAINS), random.choice(STYLES), 6)))

    seen = set()
    if OUT.exists():
        for line in OUT.open(encoding="utf-8"):
            seen.add(json.loads(line)["text"])
    with OUT.open("a", encoding="utf-8") as f:
        for b in range(0, len(jobs), 16):
            batch = jobs[b:b + 16]
            chats = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                              {"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True) for _, _, p in batch]
            enc = tok(chats, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=900, do_sample=True, temperature=0.95, top_p=0.95)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            kept = 0
            for (cat, label, _), t in zip(batch, texts):
                for s in parse(t):
                    if s in seen:
                        continue
                    seen.add(s)
                    h = int(hashlib.sha1(s.encode()).hexdigest(), 16) % 100
                    f.write(json.dumps({"text": s, "label": label, "source": f"synth_{cat}",
                                        "split": "test" if h < 10 else "train"}, ensure_ascii=False) + "\n")
                    kept += 1
            f.flush()
            print(f"batch {b // 16 + 1}/{len(jobs) // 16}: +{kept} (total {len(seen)})", flush=True)


if __name__ == "__main__":
    main()
