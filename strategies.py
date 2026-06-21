#!/usr/bin/env python3
"""Стратегии управления контекстом (День 10) — БЕЗ summary.

Три способа решить, что отправлять модели в качестве контекста:

  • sliding_window — только последние N реплик, остальное отбрасываем;
  • facts          — отдельный блок key-value «facts» (цель, ограничения,
                     предпочтения, решения, договорённости) + последние N реплик;
                     facts обновляются LLM после каждого хода пользователя;
  • branching      — полная история ТЕКУЩЕЙ ветки (ветвление живёт в store).

Стратегия выбирается для каждого чата и переключается на лету.
"""

from __future__ import annotations

import json

from llm_client import LLMClient

STRATEGIES = ("sliding_window", "facts", "branching")


def _tail(history: list[dict], keep_last: int) -> list[dict]:
    return history[-keep_last:] if keep_last > 0 else []


def facts_message(facts: dict) -> dict:
    """Системное сообщение с key-value памятью."""
    lines = "\n".join(f"- {k}: {v}" for k, v in facts.items())
    return {
        "role": "system",
        "content": "Важные факты диалога (key-value память). Учитывай их при "
                   "ответе:\n" + lines,
    }


def build_payload(strategy: str, system_msg: dict, history: list[dict],
                  new_user: dict, facts: dict, keep_last: int) -> list[dict]:
    """Собирает payload для модели по выбранной стратегии."""
    if strategy == "sliding_window":
        return [system_msg, *_tail(history, keep_last), new_user]
    if strategy == "facts":
        head = [system_msg]
        if facts:
            head.append(facts_message(facts))
        return [*head, *_tail(history, keep_last), new_user]
    # branching — полная история текущей ветки (обрезкой не управляем)
    return [system_msg, *history, new_user]


def _parse_obj(text: str) -> dict | None:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):] if "{" in t else t
    try:
        data = json.loads(t)
        return data if isinstance(data, dict) else None
    except ValueError:
        pass
    if "{" in t and "}" in t:
        try:
            data = json.loads(t[t.find("{"): t.rfind("}") + 1])
            return data if isinstance(data, dict) else None
        except ValueError:
            return None
    return None


def update_facts(client: LLMClient, model: str, facts: dict,
                 user_text: str, assistant_text: str | None = None):
    """Обновляет key-value память по новому обмену. Возвращает (facts, usage)."""
    sys = {
        "role": "system",
        "content": (
            "Ты ведёшь КЛЮЧ-ЗНАЧЕНИЕ память диалога. Возвращай ТОЛЬКО "
            "JSON-объект вида {\"ключ\": \"значение\"} с важными данными: "
            "цель, ограничения, предпочтения, решения, договорённости, факты "
            "о пользователе и проекте. Обновляй существующие ключи, добавляй "
            "новые, ничего не выдумывай. Без markdown и пояснений."
        ),
    }
    exchange = f"Пользователь: {user_text}"
    if assistant_text:
        exchange += f"\nАссистент: {assistant_text}"
    usr = {
        "role": "user",
        "content": (
            f"Текущие факты (JSON):\n{json.dumps(facts, ensure_ascii=False)}\n\n"
            f"Новый обмен репликами:\n{exchange}\n\n"
            "Верни обновлённый JSON-объект фактов."
        ),
    }
    res = client.chat([sys, usr], model=model, temperature=0.1)
    new = _parse_obj(res.content)
    return (new if new is not None else facts), res.usage
