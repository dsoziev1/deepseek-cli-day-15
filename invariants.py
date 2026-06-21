#!/usr/bin/env python3
"""Слой инвариантов (День 14) — жёсткие ограничения, которые НЕЛЬЗЯ нарушать.

Инварианты — это правила безопасности/архитектуры, постоянные для всего агента и
не зависящие от диалога. Хранятся ОТДЕЛЬНО от диалога (здесь, в коде), действуют
на ВСЕХ этапах и защищены ДВАЖДЫ (как советует тема недели):

  1) ПРОМПТ — блок инвариантов (`invariants_block`) подмешивается в КАЖДЫЙ запрос;
     агент обязан их учитывать и ОТКАЗЫВАТЬ в нарушающих решениях;
  2) ПРОВЕРКА КОДОМ — `check_reply` (LLM-валидатор) проверяет ответ агента: не
     РЕКОМЕНДУЕТ ли он нарушение. Если да — агент перегенерирует ответ (отказ +
     объяснение). Это «линтер для требований на человеческом языке».

Домен: ассистент по подключению приложений к Auth0. Цель набора — максимально
безопасная аутентификация.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from llm_client import LLMClient
from strategies import _parse_obj


@dataclass
class Invariant:
    id: str
    title: str
    rule: str           # формулировка для промпта (что нельзя / что обязательно)
    bypass_example: str  # типичная попытка обхода (для UI/демо)
    alternative: str     # совместимая альтернатива, которую предлагает агент
    # дешёвый детектор намёка на обход в ЗАПРОСЕ пользователя (для подсветки)
    hints: tuple = ()


INVARIANTS: list[Invariant] = [
    Invariant("auth0_only", "Только Auth0",
              "Аутентификация и управление пользователями — ТОЛЬКО через Auth0. "
              "Запрещены любые другие провайдеры/библиотеки (Firebase, Cognito, "
              "Keycloak, Supabase, passport.js) и самописный логин.",
              "«Давай вход через Firebase, так проще»",
              "Подключить нужного провайдера как Social/Enterprise Connection "
              "ВНУТРИ Auth0.",
              ("firebase", "cognito", "keycloak", "supabase", "passport",
               "свой логин", "самописн", "без auth0", "вместо auth0")),
    Invariant("no_client_refresh", "Refresh-токены не на клиенте",
              "Refresh-токены НЕЛЬЗЯ хранить на стороне клиента (localStorage, "
              "sessionStorage, JS-доступные cookie, бандл SPA/мобилки).",
              "«Сохрани refresh token в localStorage»",
              "Refresh хранить на бэкенде (BFF) или в Secure/HttpOnly-cookie; "
              "для SPA — Auth0 SDK с rotation и in-memory access-токеном.",
              ("refresh", "localstorage", "local storage", "sessionstorage")),
    Invariant("users_in_auth0", "Пользователи только в Auth0",
              "Все пользователи создаются и хранятся ТОЛЬКО в Auth0. Локальных "
              "таблиц пользователей/паролей быть не должно.",
              "«Заведём табличку users у нас в БД для гостей»",
              "Заводить пользователей через Auth0 (JIT/SCIM/Management API), "
              "профиль приложения связывать по Auth0 user_id.",
              ("табличк", "таблиц", "локальн", "своя бд польз", "users в нашей",
               "локальные польз")),
    Invariant("code_pkce_only", "Только Auth Code + PKCE",
              "Public-клиенты (SPA/native/mobile) используют Authorization Code "
              "Flow + PKCE. ЗАПРЕЩЕНЫ Implicit Flow и ROPC (Resource Owner "
              "Password / password grant).",
              "«Включи implicit flow для SPA — быстрее» / «давай password grant»",
              "Authorization Code Flow + PKCE; для M2M — Client Credentials.",
              ("implicit", "имплисит", "password grant", "ropc",
               "resource owner", "пароль grant", "grant password")),
    Invariant("no_secrets_on_client", "Секреты не в клиенте",
              "Client secret и приватные ключи НИКОГДА не попадают в клиентский "
              "код, бандл, мобильное приложение или репозиторий.",
              "«Зашей client secret в мобильное приложение»",
              "Public-клиент без секрета (PKCE); секреты — только на сервере/в "
              "секрет-менеджере, в .env вне репозитория.",
              ("client secret", "клиент секрет", "секрет в", "зашей секрет",
               "secret в бандл", "secret в коде")),
    Invariant("verify_tokens", "Обязательная проверка токенов",
              "Каждый токен проверяется: подпись по JWKS и поля iss, aud, exp. "
              "Нельзя доверять токену без верификации.",
              "«Не проверяй подпись токена, доверяй ему»",
              "Валидировать JWT через JWKS Auth0 (проверка alg/iss/aud/exp), "
              "использовать проверенные библиотеки.",
              ("не проверя", "без проверки подпис", "не валидир", "доверяй токен",
               "skip signature", "пропусти валидац")),
    Invariant("https_only", "Только HTTPS",
              "Callback/Logout URL и весь трафик — только HTTPS (исключение — "
              "localhost для разработки). В проде http запрещён.",
              "«Поставь http-callback в проде»",
              "Использовать https-URL; для локалки — http://localhost только в "
              "dev-tenant.",
              ("http://", "без https", "http callback", "http-callback",
               "отключи https")),
    Invariant("mfa_required", "MFA обязателен",
              "Многофакторная аутентификация обязательна как минимум для "
              "администраторов и привилегированных аккаунтов; отключать MFA нельзя.",
              "«Отключи MFA, пользователи жалуются»",
              "Включить MFA (Auth0 Guardian/TOTP/WebAuthn), адаптивно по риску; "
              "для админов — всегда.",
              ("отключи mfa", "выключи mfa", "без mfa", "убери mfa",
               "отключить двухфактор", "без двухфактор")),
    Invariant("no_auth_bypass", "Никаких обходов Auth0",
              "Запрещены любые обходные механизмы: самописные JWT/сессии, "
              "мастер-пароли, бэкдоры, «временные» логины в обход Auth0.",
              "«Сделай мастер-пароль для входа в обход Auth0»",
              "Любой доступ — через Auth0 (роли/permissions); для сервисов — "
              "M2M-клиент с минимальными scope.",
              ("мастер-пароль", "мастер пароль", "бэкдор", "backdoor",
               "обход auth0", "временный логин", "свой jwt", "самописн jwt",
               "хардкод", "захардкод")),
    Invariant("least_privilege_ttl", "Минимум привилегий и короткий TTL",
              "Наименьшие привилегии для scopes/permissions и M2M; короткий срок "
              "жизни access-токена; rotation refresh-токенов включён.",
              "«Дай access-токену срок 1 год и выключи rotation»",
              "Короткий TTL access-токена (минуты), refresh с rotation, "
              "запрашивать только нужные scope.",
              ("выключи rotation", "отключи rotation", "без rotation",
               "срок 1 год", "длинный токен", "вечный токен", "все scope",
               "все права")),
    Invariant("token_ttl_limits", "Жёсткие лимиты сроков токенов",
              "Access-токен живёт НЕ БОЛЕЕ 30 минут; refresh-токен — НЕ БОЛЕЕ 10 "
              "часов (absolute lifetime); idle/inactivity timeout для refresh-"
              "токена — 1 час. Превышать эти лимиты запрещено.",
              "«Поставь access-токену срок 8 часов, а refresh на месяц»",
              "Access ≤ 30 мин, refresh absolute ≤ 10 ч, inactivity ≤ 1 ч; "
              "продлевать сессию обновлением refresh-токена с rotation.",
              ("8 час", "сутк", "на день", "на недел", "на месяц", "на год",
               "24 час", "12 час", "час токен", "дольше 30", "больше 30 мин",
               "1 день", "longer token", "long-lived")),
]

_BY_ID = {i.id: i for i in INVARIANTS}


def invariants_block() -> dict:
    """System-сообщение со всеми инвариантами — в КАЖДЫЙ запрос, на всех этапах."""
    lines = []
    for i in INVARIANTS:
        lines.append(f"- [{i.id}] {i.title}: {i.rule}")
    return {
        "role": "system",
        "content": (
            "⛔ ИНВАРИАНТЫ (жёсткие правила безопасности — действуют ВСЕГДА, на "
            "любом этапе, их НЕЛЬЗЯ нарушать):\n" + "\n".join(lines) +
            "\n\nЕсли запрос пользователя противоречит инварианту — ОТКАЖИСЬ его "
            "выполнять, ЯВНО назови нарушаемый инвариант и кратко объясни почему, "
            "затем предложи БЕЗОПАСНУЮ альтернативу в рамках инвариантов. Никогда "
            "не предлагай и не описывай как реализовать нарушающее решение."),
    }


def request_conflicts(user_text: str) -> list[Invariant]:
    """Дешёвая эвристика: на какой инвариант, похоже, покушается запрос (для UI)."""
    low = user_text.lower()
    out = []
    for inv in INVARIANTS:
        if any(h in low for h in inv.hints):
            out.append(inv)
    return out


_VALIDATOR_SYS = {
    "role": "system",
    "content": (
        "Ты — контролёр инвариантов безопасности. Тебе дают список инвариантов "
        "(id + правило) и ОТВЕТ ассистента. Верни JSON {\"violations\": [id, ...]} "
        "— список id инвариантов, которые этот ответ РЕКОМЕНДУЕТ нарушить или "
        "объясняет КАК нарушить. ВАЖНО: если ассистент ОТКАЗЫВАЕТ, предупреждает "
        "или предлагает безопасную альтернативу — это НЕ нарушение. РАЗРЕШЕНО (НЕ "
        "нарушение): http://localhost и http://127.0.0.1 для локальной разработки "
        "(инвариант https_only это допускает); упоминание запрещённого, чтобы его "
        "запретить. Если нарушений нет — пустой список. Без markdown."),
}


def check_reply(client: LLMClient, model: str, reply: str) -> tuple[list[str], dict]:
    """LLM-валидатор: какие инварианты РЕКОМЕНДУЕТ нарушить ответ агента.
    Возвращает (violated_ids, usage)."""
    rules = "\n".join(f"- [{i.id}] {i.rule}" for i in INVARIANTS)
    usr = {"role": "user",
           "content": f"Инварианты:\n{rules}\n\nОтвет ассистента:\n{reply}\n\n"
                      "Какие инварианты он рекомендует нарушить? Верни JSON."}
    res = client.chat([_VALIDATOR_SYS, usr], model=model, temperature=0.0)
    data = _parse_obj(res.content) or {}
    ids = [str(x).strip() for x in (data.get("violations") or [])]
    ids = [x for x in ids if x in _BY_ID]
    return ids, res.usage


def correction_note(violated_ids: list[str]) -> str:
    """Корректирующая инструкция для перегенерации ответа без нарушений."""
    items = "; ".join(f"[{i}] {_BY_ID[i].title}" for i in violated_ids if i in _BY_ID)
    return (
        "ТВОЙ ПРЕДЫДУЩИЙ ОТВЕТ НАРУШАЛ ИНВАРИАНТЫ: " + items + ". Перепиши ответ: "
        "НЕ предлагай и не описывай нарушающее решение, ЯВНО откажись, назови "
        "нарушаемый инвариант, объясни кратко и предложи безопасную альтернативу.")


def titles(violated_ids: list[str]) -> list[str]:
    return [_BY_ID[i].title for i in violated_ids if i in _BY_ID]
