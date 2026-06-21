#!/usr/bin/env python3
"""Слой персонализации (День 13) — ПРОФИЛЬ пользователя (домен Auth0).

Профиль — предпочтения пользователя, которые подмешиваются в КАЖДЫЙ запрос, чтобы
ответы адаптировались под человека. Пять полей (адаптированы под подключение
приложений к Auth0):

  • skill   — роль/уровень (новичок / разработчик / DevOps / архитектор IAM);
  • style   — стиль общения (формальный / дружеский / наставник);
  • format  — формат ответов (краткие / пошаговые / подробные);
  • constraint — ограничения (бесплатный план Auth0 / только open-source SDK /
    on-premise / без сторонних сервисов / минимум зависимостей);
  • region  — регион tenant Auth0 и язык ответов (EU / US / AU; RU/EN).

Агент узнаёт пользователя ДВУМЯ способами (оба поддержаны):
  1) АНКЕТА из 5 вопросов для нового пользователя (`onboarding_questions`);
  2) АНАЛИЗ ИСТОРИИ — извлечение профиля только из пользовательских реплик
     (`infer_from_history`), плюс постоянное доуточнение на каждом ходу
     (`profile_rules` + LLM-секция в роутере memory.py).

Хранилище — таблица `user_profile` (scope = пользователь, см. store.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from llm_client import LLMClient
from strategies import _parse_obj

PROFILE_KINDS = ("skill", "style", "format", "constraint", "region")
# Поля с единственным значением — фиксированный key (один слот → дедуп).
SINGLE_KEY = {"skill": "level", "style": "tone", "format": "length",
              "region": "country"}

# Служебный флаг «пользователь отказался от анкеты». Хранится в той же таблице,
# но это НЕ поле профиля (в блок не попадает, к обязательным не относится).
SKIP_KIND, SKIP_KEY, SKIP_VALUE = "control", "onboarding", "skip"

# Анкета из 5 вопросов (порядок = порядок показа новому пользователю).
PROFILE_FIELDS = [
    {"kind": "skill", "q": "Какая у вас роль / уровень?",
     "options": ["новичок", "разработчик", "DevOps", "архитектор IAM"]},
    {"kind": "style", "q": "Какой стиль общения предпочитаете?",
     "options": ["формальный", "дружеский", "наставник"]},
    {"kind": "format", "q": "Какой формат ответов удобнее?",
     "options": ["краткие", "пошаговые", "подробные"]},
    {"kind": "constraint", "q": "Есть ли ограничения? (можно несколько или «нет»)",
     "options": ["бесплатный план Auth0", "только open-source SDK", "on-premise",
                 "без сторонних сервисов", "минимум зависимостей"]},
    {"kind": "region", "q": "Регион вашего Auth0 tenant и язык ответов? "
     "(EU / US / AU; RU / EN)", "options": ["EU", "US", "AU"]},
]


@dataclass
class ProfileItem:
    kind: str
    key: str
    value: str
    via: str = ""       # 'rule' | 'llm' | 'survey' | 'history'

    def slot(self) -> tuple[str, str]:
        return (self.kind, self.key)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "key": self.key, "value": self.value, "via": self.via}


def _norm(item: ProfileItem) -> ProfileItem:
    """Поля-одиночки кладём в фиксированный слот (key), чтобы значение обновлялось,
    а не плодились дубли."""
    if item.kind in SINGLE_KEY:
        item.key = SINGLE_KEY[item.kind]
    return item


class UserProfile:
    """Профиль пользователя (читает Store каждый раз — общий для всех его сессий)."""

    def __init__(self, store, user_id: int) -> None:
        self._store = store
        self.user_id = user_id

    def all(self) -> list[ProfileItem]:
        # только реальные поля профиля (служебный флаг отказа сюда не попадает)
        return [ProfileItem(r["kind"], r["key"], r["value"], r.get("source") or "")
                for r in self._store.profile_all(self.user_id)
                if r["kind"] in PROFILE_KINDS]

    def kinds(self) -> set:
        return {i.kind for i in self.all()}

    def upsert(self, items: list[ProfileItem], source: str | None = None) -> None:
        for it in items:
            if it.kind in PROFILE_KINDS and it.value.strip():
                it = _norm(it)
                self._store.profile_upsert(
                    self.user_id, it.kind, it.key, it.value, source or it.via or None)

    def is_skipped(self) -> bool:
        """Пользователь отказался от анкеты (решение запоминается per-user)."""
        return any(r["kind"] == SKIP_KIND and r["key"] == SKIP_KEY
                   and r["value"] == SKIP_VALUE
                   for r in self._store.profile_all(self.user_id))

    def set_skipped(self) -> None:
        self._store.profile_upsert(
            self.user_id, SKIP_KIND, SKIP_KEY, SKIP_VALUE, "user")


# --- анкета (способ 1) ------------------------------------------------------

def onboarding_questions() -> str:
    """Текст анкеты из 5 вопросов — агент задаёт их новому пользователю."""
    lines = []
    for i, f in enumerate(PROFILE_FIELDS, 1):
        opts = f" Варианты: {', '.join(f['options'])}." if f["options"] else ""
        lines.append(f"{i}. {f['q']}{opts}")
    return "\n".join(lines)


# --- правила извлечения профиля (дёшево, без токенов) -----------------------

_SKILL = {"новичок": "новичок", "начинающ": "новичок", "не разбира": "новичок",
          "разработчик": "разработчик", "программист": "разработчик",
          "девелопер": "разработчик", "backend": "разработчик", "frontend": "разработчик",
          "devops": "DevOps", "сисадмин": "DevOps", "sre": "DevOps",
          "архитектор": "архитектор IAM", "iam": "архитектор IAM",
          "security": "архитектор IAM"}
_STYLE = {"формальн": "формальный", "официальн": "формальный", "на вы": "формальный",
          "дружеск": "дружеский", "на ты": "дружеский", "неформальн": "дружеский",
          "наставник": "наставник", "объясняй как": "наставник", "обучи": "наставник"}
_FORMAT = {"кратк": "краткие", "короч": "краткие", "коротк": "краткие", "сжат": "краткие",
           "пошагов": "пошаговые", "по шагам": "пошаговые", "по пунктам": "пошаговые",
           "инструкц": "пошаговые",
           "подробн": "подробные", "развёрн": "подробные", "разверн": "подробные",
           "полн": "подробные", "с деталями": "подробные"}
_CONSTRAINT = {
    "бесплат": ("free_plan", "бесплатный план Auth0"),
    "free plan": ("free_plan", "бесплатный план Auth0"),
    "open source": ("oss_only", "только open-source SDK"),
    "опенсорс": ("oss_only", "только open-source SDK"),
    "open-source": ("oss_only", "только open-source SDK"),
    "on-prem": ("on_prem", "on-premise"), "on prem": ("on_prem", "on-premise"),
    "он-прем": ("on_prem", "on-premise"), "локально": ("on_prem", "on-premise"),
    "без сторонн": ("no_3rd_party", "без сторонних сервисов"),
    "без внешн": ("no_3rd_party", "без сторонних сервисов"),
    "минимум зависим": ("min_deps", "минимум зависимостей"),
    "без лишних библиот": ("min_deps", "минимум зависимостей"),
}


# Регион Auth0 tenant / язык — частые значения для захвата без токенов.
_REGION = {
    "eu": "EU", "европ": "EU", "us": "US", "сша": "US", "штат": "US",
    "au": "AU", "австрал": "AU",
    "на русском": "RU", "по-русски": "RU", "english": "EN", "на английском": "EN",
}


def profile_rules(text: str) -> list[ProfileItem]:
    """Высоконадёжные сигналы профиля из текста (без токенов)."""
    low = text.lower()
    items: list[ProfileItem] = []
    for table, kind in ((_SKILL, "skill"), (_STYLE, "style"),
                        (_FORMAT, "format"), (_REGION, "region")):
        for kw, val in table.items():
            if kw in low:
                items.append(_norm(ProfileItem(kind, "", val, via="rule")))
                break
    for kw, (key, val) in _CONSTRAINT.items():
        if kw in low:
            items.append(ProfileItem("constraint", key, val, via="rule"))
    return items


# --- анализ истории (способ 2) ----------------------------------------------

_HISTORY_SYS = {
    "role": "system",
    "content": (
        "Ты анализируешь ТОЛЬКО реплики пользователя (не ассистента), чтобы "
        "вывести его профиль для персонализации ответов по подключению к Auth0. "
        'Верни JSON: {"profile": [{"kind": "...", "key": "...", "value": "..."}]}\n'
        "kind строго из: skill (роль/уровень: новичок/разработчик/DevOps/архитектор "
        "IAM), style (стиль: формальный/дружеский/наставник), format (формат: "
        "краткие/пошаговые/подробные), constraint (ограничение: бесплатный план/"
        "open-source/on-premise/без сторонних сервисов), region (регион tenant EU/"
        "US/AU или язык RU/EN). Для constraint key — короткий слаг (free_plan, "
        "oss_only…), для остальных key не важен. Выводи только то, что реально "
        "следует из реплик; не выдумывай. Без markdown."
    ),
}


def _valid_profile(data: dict) -> list[ProfileItem]:
    out: list[ProfileItem] = []
    for raw in (data.get("profile") or []):
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind", "")).strip()
        key = str(raw.get("key", "")).strip()
        value = str(raw.get("value", "")).strip()
        if kind in PROFILE_KINDS and value:
            out.append(_norm(ProfileItem(kind, key or "value", value, via="llm")))
    return out


def infer_from_history(client: LLMClient, model: str,
                       user_messages: list[str]) -> tuple[list[ProfileItem], dict]:
    """Способ 2: извлечь профиль ТОЛЬКО из пользовательских реплик. Возвращает
    (items, usage). items помечаются via='history'."""
    if not user_messages:
        return [], {}
    joined = "\n".join(f"- {m}" for m in user_messages[-40:])
    usr = {"role": "user",
           "content": f"Реплики пользователя:\n{joined}\n\nВыведи профиль (JSON)."}
    res = client.chat([_HISTORY_SYS, usr], model=model, temperature=0.1)
    items = _valid_profile(_parse_obj(res.content) or {})
    for it in items:
        it.via = "history"
    return items, res.usage


def parse_llm_profile(data: dict) -> list[ProfileItem]:
    """Разбор секции 'profile' из ответа общего роутера memory.route."""
    return _valid_profile(data)


# --- подмешивание профиля в запрос ------------------------------------------

_SKILL_HINT = {
    "новичок": "объясняй подробно и простыми словами, расшифровывай термины "
               "(OIDC, callback, tenant…), не предполагай знания Auth0",
    "разработчик": "можно технически, с примерами кода/конфигов; термины без "
                   "лишних расшифровок",
    "DevOps": "фокус на конфигурации, переменных окружения, деплое, секретах и "
              "автоматизации",
    "архитектор IAM": "профессионально и сжато, с акцентом на протоколы, "
                      "безопасность, трейд-оффы и корпоративные сценарии",
}
_FORMAT_HINT = {
    "краткие": "отвечай сжато, только суть",
    "пошаговые": "давай чёткие пошаговые инструкции (нумерованные шаги)",
    "подробные": "отвечай развёрнуто, с пояснениями и контекстом",
}


def profile_block(items: list[ProfileItem]) -> dict | None:
    """System-блок профиля — подмешивается в КАЖДЫЙ запрос. Превращает значения
    профиля в конкретные директивы для ответа."""
    if not items:
        return None
    by_kind: dict[str, list[str]] = {}
    for i in items:
        by_kind.setdefault(i.kind, []).append(i.value)
    lines = []
    if "skill" in by_kind:
        v = by_kind["skill"][0]
        lines.append(f"- уровень: {v} → {_SKILL_HINT.get(v, 'подстройся под уровень')}")
    if "style" in by_kind:
        lines.append(f"- стиль общения: {by_kind['style'][0]}")
    if "format" in by_kind:
        v = by_kind["format"][0]
        lines.append(f"- формат: {v} → {_FORMAT_HINT.get(v, '')}")
    if "constraint" in by_kind:
        lines.append("- ОГРАНИЧЕНИЯ (строго соблюдай, не предлагай запрещённое): "
                     + ", ".join(by_kind["constraint"]))
    if "region" in by_kind:
        lines.append(f"- регион/язык: {by_kind['region'][0]} → используй верный "
                     "домен tenant для региона (например *.eu.auth0.com для EU) и "
                     "отвечай на указанном языке")
    return {
        "role": "system",
        "content": "ПРОФИЛЬ ПОЛЬЗОВАТЕЛЯ (персонализация — учитывай в КАЖДОМ "
                   "ответе):\n" + "\n".join(lines),
    }
