#!/usr/bin/env python3
"""Слой токенов (День 8): оценка количества токенов, лимиты и стоимость.

Зачем: каждый запрос к LLM — это НЕ просто текст, а N токенов, за которые
платят и которые ограничены контекстным окном модели. По мере диалога история
растёт → растут и токены запроса (вся история шлётся каждый раз), и стоимость.
Когда история превышает контекстное окно — запрос ломается.

Два источника чисел:
  1. ТОЧНО — поле `usage` в ответе DeepSeek (prompt/completion/total tokens).
     Это «факт по итогу» и основа для стоимости.
  2. ОЦЕНКА — локальный estimate_* ДО отправки. Нужен, чтобы заранее понять,
     не переполним ли контекст (без сетевого запроса). Считаем по
     документированной эвристике DeepSeek:
        ~0.3 токена на обычный символ, ~0.6 на иероглиф (CJK).
     Это приближение: точное число всегда даёт API.

Цены и лимиты вынесены в константы/переменные окружения — их легко обновить,
не трогая логику.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# --- Контекстное окно модели (в токенах) -------------------------------------
# ВНИМАНИЕ: значения сверяйте с актуальной докой DeepSeek. deepseek-chat
# поколения V3/начала V4 — 64K. Переопределяется env DEEPSEEK_CONTEXT_LIMIT.
MODEL_CONTEXT = {
    "deepseek-chat": 65536,       # 64K
    "deepseek-reasoner": 65536,   # 64K
    "deepseek-v4-flash": 131072,  # 128K (проверьте)
    "deepseek-v4-pro": 131072,    # 128K (проверьте)
}
DEFAULT_CONTEXT = 65536

# Резерв под ответ модели: контекст делится между входом (история) и выходом.
# Если вход почти равен лимиту — модели некуда писать ответ.
DEFAULT_OUTPUT_RESERVE = 4096

# --- Цена (USD за 1 млн токенов) ---------------------------------------------
# ПЛЕЙСХОЛДЕР по публичной тарификации deepseek-chat. Реальные цены сверяйте на
# https://platform.deepseek.com/  и/или переопределяйте через env.
PRICE_INPUT_CACHE_MISS = float(os.environ.get("DEEPSEEK_PRICE_INPUT", "0.27"))
PRICE_INPUT_CACHE_HIT = float(os.environ.get("DEEPSEEK_PRICE_INPUT_HIT", "0.07"))
PRICE_OUTPUT = float(os.environ.get("DEEPSEEK_PRICE_OUTPUT", "1.10"))

# Накладные токены на одну реплику (роль + служебное оформление сообщения) и
# на «затравку» ответа — как в подсчёте OpenAI-совместимых API. Приближённо.
_PER_MESSAGE_OVERHEAD = 4
_PRIMING_OVERHEAD = 3


def context_limit(model: str) -> int:
    """Лимит контекстного окна модели в токенах (env имеет приоритет)."""
    env = os.environ.get("DEEPSEEK_CONTEXT_LIMIT")
    if env:
        return int(env)
    return MODEL_CONTEXT.get(model, DEFAULT_CONTEXT)


def _is_cjk(ch: str) -> bool:
    """Грубо: иероглифы CJK (для них эвристика DeepSeek даёт ~0.6 ток/символ)."""
    o = ord(ch)
    return (
        0x4E00 <= o <= 0x9FFF      # CJK Unified Ideographs
        or 0x3040 <= o <= 0x30FF   # Hiragana/Katakana
        or 0xAC00 <= o <= 0xD7A3   # Hangul
    )


def estimate_tokens(text: str) -> int:
    """Оценка числа токенов в строке по эвристике DeepSeek (приближённо).

    Точное число даёт только API. Используем ДО отправки — чтобы предсказать
    переполнение контекста и не делать заведомо обречённый запрос.
    """
    if not text:
        return 0
    total = 0.0
    for ch in text:
        total += 0.6 if _is_cjk(ch) else 0.3
    return max(1, round(total))


def estimate_messages_tokens(messages: list[dict]) -> int:
    """Оценка токенов для ВСЕЙ истории (как она уйдёт в запрос)."""
    total = _PRIMING_OVERHEAD
    for m in messages:
        total += _PER_MESSAGE_OVERHEAD + estimate_tokens(m.get("content", ""))
    return total


@dataclass
class Usage:
    """Токены одного обмена. Точные значения — из поля usage ответа DeepSeek."""

    prompt_tokens: int       # токены запроса = ВСЯ история, ушедшая модели
    completion_tokens: int   # токены ответа модели
    total_tokens: int
    cache_hit_tokens: int = 0   # из них во входе попало в кэш (дешевле)
    cache_miss_tokens: int = 0

    @classmethod
    def from_api(cls, usage: dict) -> "Usage":
        """Разбирает блок usage из ответа DeepSeek."""
        prompt = usage.get("prompt_tokens", 0)
        hit = usage.get("prompt_cache_hit_tokens", 0)
        miss = usage.get("prompt_cache_miss_tokens", max(0, prompt - hit))
        return cls(
            prompt_tokens=prompt,
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            cache_hit_tokens=hit,
            cache_miss_tokens=miss,
        )

    def input_cost_usd(self) -> float:
        """Стоимость ВХОДА (запрос/история) в USD, с учётом кэш-хитов."""
        return (
            self.cache_hit_tokens * PRICE_INPUT_CACHE_HIT
            + self.cache_miss_tokens * PRICE_INPUT_CACHE_MISS
        ) / 1_000_000

    def output_cost_usd(self) -> float:
        """Стоимость ВЫХОДА (ответ модели) в USD."""
        return self.completion_tokens * PRICE_OUTPUT / 1_000_000

    def cost_usd(self) -> float:
        """Полная стоимость обмена в USD = вход + выход."""
        return self.input_cost_usd() + self.output_cost_usd()


def cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    """Грубая стоимость по числу токенов (без учёта кэша) — для оценок."""
    return (
        prompt_tokens * PRICE_INPUT_CACHE_MISS
        + completion_tokens * PRICE_OUTPUT
    ) / 1_000_000


class ContextOverflowError(Exception):
    """История не помещается в контекстное окно модели (с учётом резерва).

    Несёт числа, чтобы показать ИМЕННО что сломалось: сколько токенов в
    истории против лимита.
    """

    def __init__(self, needed: int, limit: int, reserve: int) -> None:
        self.needed = needed
        self.limit = limit
        self.reserve = reserve
        super().__init__(
            f"Контекст переполнен: история ~{needed} токенов + резерв под ответ "
            f"{reserve} > лимит модели {limit}. Запрос не отправлен."
        )
