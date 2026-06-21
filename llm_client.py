#!/usr/bin/env python3
"""Слой 1 — транспорт к LLM (День 6).

LLMClient — тонкий HTTP-клиент к OpenAI-совместимому API DeepSeek.
Знает ТОЛЬКО как отправить список messages и вернуть текст ответа.
Ничего не знает про сессии, историю диалога и системный промпт —
это забота слоя Agent.

Стек: httpx (синхронный клиент; FastAPI-обработчик зовёт его через
run_in_executor / threadpool, чтобы не блокировать event loop).

Эндпоинт и модель сверены с актуальной докой:
  base_url: https://api.deepseek.com
  endpoint: /chat/completions
  модель по умолчанию: deepseek-chat
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field

import httpx


@dataclass
class ChatResult:
    """Результат одного вызова chat(): текст ответа + точный учёт токенов.

    День 8: помимо текста нам нужен блок `usage` из ответа DeepSeek
    (prompt/completion/total tokens) — это ТОЧНЫЙ источник для подсчёта
    токенов и стоимости. Раньше (day6/7) chat() возвращал только строку.
    """

    content: str
    usage: dict = field(default_factory=dict)

# Отдельный логгер для обмена с LLM. Своя настройка (handler + propagate=False),
# чтобы лог был виден независимо от конфигурации uvicorn и не дублировался.
logger = logging.getLogger("deepseek.llm")


def _ensure_logging() -> None:
    """Один раз вешает handler на наш логгер, чтобы JSON попадал в консоль."""
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s [llm] %(message)s", "%H:%M:%S")
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # не дублировать через root/uvicorn-логгеры


def _dump(obj) -> str:
    """Красивый JSON для лога: с отступами и без \\uXXXX (читаемая кириллица)."""
    return json.dumps(obj, ensure_ascii=False, indent=2)


class LLMError(Exception):
    """Понятная ошибка обращения к LLM (нет ключа, сеть, не-2xx ответ).

    Веб-слой ловит её и отдаёт пользователю аккуратный JSON,
    а не 500-стектрейс."""


class LLMClient:
    """Транспорт к DeepSeek. Один метод — chat(messages) -> текст.

    Экземпляр переиспользуемый и потокобезопасный: держит внутри
    httpx.Client с пулом соединений. Создаётся один на процесс и
    передаётся в каждый Agent через конструктор (DI).
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        timeout: float = 60.0,
        log_bodies: bool | None = None,
    ) -> None:
        if not api_key:
            # Падаем сразу на старте, а не на первом запросе пользователя.
            raise LLMError("Не задан DEEPSEEK_API_KEY (см. .env.example).")
        self._api_key = api_key
        # Логировать ли полные JSON запросов/ответов. По умолчанию — да;
        # выключается через DEEPSEEK_LOG_BODIES=0 (или явным аргументом).
        if log_bodies is None:
            log_bodies = os.environ.get("DEEPSEEK_LOG_BODIES", "1") != "0"
        self._log_bodies = log_bodies
        if log_bodies:
            _ensure_logging()
        self._client = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    def chat(
        self,
        messages: list[dict],
        model: str = "deepseek-chat",
        temperature: float = 0.7,
    ) -> ChatResult:
        """Один запрос к /chat/completions. Возвращает ChatResult(текст, usage).

        messages — полная история диалога (system + чередование user/assistant),
        её собирает и владеет ею Agent. Клиент лишь сериализует и шлёт.

        В ChatResult.usage лежит точный учёт токенов из ответа DeepSeek —
        его использует слой токенов (day8) для подсчёта и стоимости.
        """
        body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        # --- ЛОГ ЗАПРОСА: полный JSON, уходящий в DeepSeek (вся история messages).
        if self._log_bodies:
            logger.info(
                "→ POST %s/chat/completions\n%s",
                self._client.base_url,
                _dump(body),
            )
        try:
            resp = self._client.post("/chat/completions", json=body)
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            # Не-2xx от DeepSeek (неверный ключ, перегрузка, плохой запрос).
            # Логируем сырое тело ошибки целиком — пригодится при отладке.
            if self._log_bodies:
                logger.info(
                    "← HTTP %s (ошибка)\n%s",
                    e.response.status_code,
                    e.response.text or "(пустое тело)",
                )
            detail = _safe_error_detail(e.response)
            raise LLMError(
                f"DeepSeek вернул HTTP {e.response.status_code}: {detail}"
            ) from e
        except httpx.HTTPError as e:
            # Сетевые проблемы: таймаут, DNS, обрыв соединения.
            if self._log_bodies:
                logger.info("← сетевая ошибка: %s", e)
            raise LLMError(f"Сетевая ошибка при запросе к DeepSeek: {e}") from e

        # --- ЛОГ ОТВЕТА: полный JSON, который вернул DeepSeek.
        try:
            data = resp.json()
        except ValueError as e:
            if self._log_bodies:
                logger.info("← HTTP %s, не-JSON тело\n%s", resp.status_code, resp.text[:1000])
            raise LLMError(f"Неожиданный формат ответа DeepSeek: {e}") from e

        if self._log_bodies:
            logger.info("← HTTP %s\n%s", resp.status_code, _dump(data))

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"Неожиданный формат ответа DeepSeek: {e}") from e
        return ChatResult(content=content, usage=data.get("usage", {}))

    def close(self) -> None:
        self._client.close()


def _safe_error_detail(response: httpx.Response) -> str:
    """Достаёт человекочитаемое сообщение из тела ошибки DeepSeek."""
    try:
        data = response.json()
        if isinstance(data, dict) and "error" in data:
            err = data["error"]
            if isinstance(err, dict):
                return err.get("message", str(err))
            return str(err)
        return str(data)
    except ValueError:
        return response.text[:300] or "(пустое тело)"
