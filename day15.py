#!/usr/bin/env python3
"""CLI-демо дня 15: контролируемые переходы (гейты) + команда агентов.

Показывает:
  • нельзя «перепрыгнуть» этап — переход только по разрешённым рёбрам;
  • ГЕЙТЫ: нельзя в implementation без УТВЕРЖДЁННОГО плана; нельзя в support/done
    без NIST PASS; нельзя в provisioning без выбранной модели доступа (IGA);
  • попытка прыжка → отказ с объяснением;
  • разные агенты на этапах/под-ролях (оркестратор раздаёт ход);
  • корректное продолжение после паузы.

Запуск:  python3 day15.py
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

import statemachine as sm
from agent import Agent
from llm_client import LLMClient
from store import Store

load_dotenv()
os.environ.setdefault("DEEPSEEK_LOG_BODIES", "0")


def _turn(a: Agent, text: str) -> None:
    print(f"\n>>> [{a.state}] {text}")
    t = a.ask(text)
    if t.gate_block:
        print(f"    🔒 ПЕРЕХОД ЗАБЛОКИРОВАН: {t.gate_block}")
    if t.invariant_violations:
        print(f"    ⛔ инвариант переписал ответ: {t.invariant_violations}")
    tr = f"  ⚙ {t.prev_state}→{t.state}" if t.transitioned else ""
    print(f"<<< агент «{t.handled_by}» (статус: {t.agent_status}, "
          f"шаг {t.step}/{t.total_steps}){tr}")
    # день 15: оркестратор сам переключил этап и проинструктировал на следующем
    if t.advanced_chain:
        chain = " → ".join(x["stage"] for x in t.advanced_chain)
        print(f"    ▶ оркестратор переключил дальше и проинструктировал: {chain}")
    # день 15: возврат к раннему этапу + авто-проигрывание промежуточных
    if t.auto_replayed:
        chain = " → ".join(f"{x['stage']}[{x['state']}]" for x in t.auto_replayed)
        print(f"    🔁 авто-проигрывание после правки: {chain}")
    if t.detour_return:
        print(f"    ↩ активен возврат: после правки вернёмся на «{t.detour_return}»")
    print(f"    {t.reply[:220].strip()}{'…' if len(t.reply) > 220 else ''}")


# Ответы пользователя по этапам (для прогона по СОСТОЯНИЮ). На multi-агентных
# этапах нужно несколько реплик: команда работает строго по очереди (interviewer→
# analyzer→proposer; impl_sso→impl_iga; test_auth→test_iga→test_sessions).
_ANSWERS: dict[str, list[str]] = {
    "profile": ["Я разработчик, общайся дружески и пошагово, регион EU."],
    "app_intake": ["Своё веб-приложение на Python (FastAPI)."],
    "access_model": [
        "У нас сотрудники и партнёры; есть админы, менеджеры и обычные "
        "пользователи. Мультитенант не нужен.",
        "Понял, проанализируй варианты доступа в Auth0 под это.",
        "Давай RBAC с ролями admin/manager/user.",
    ],
    "provisioning": ["Пользователей добавляем через SCIM."],
    "plan": ["Да, план годится — утверждаю."],
    "implementation": [
        "SSO настроил по инструкции. Теперь настрой роли RBAC в Auth0.",
        "Готово, роли и permissions настроил.",
    ],
    "testing": [
        "Проверил вход и логаут — работает.",
        "Проверил роли и permissions в токене — ок.",
        "Сессии и сроки токенов проверил — всё хорошо.",
    ],
    "security_review": [
        "Проведи полное ревью по NIST: MFA для админов, защита токенов, короткий "
        "access и refresh с ротацией, наименьшие привилегии, журналирование — всё "
        "выполнено, подтверди вердикт.",
    ],
    "support": ["Понял рекомендации по поддержке, спасибо."],
}


def _answer_for(state: str) -> str:
    q = _ANSWERS.get(state)
    return q.pop(0) if q else "Хорошо, продолжаем дальше."


def _drive_to(a: Agent, target: str, max_turns: int = 16) -> None:
    """Прогон по СОСТОЯНИЮ: отвечаем на вопросы текущего этапа, пока не ДОЙДЁМ до
    target (темп задаёт модель). Останавливаемся при достижении/проскоке target."""
    for _ in range(max_turns):
        if sm._idx(a.state) >= sm._idx(target):
            break
        _turn(a, _answer_for(a.state))


def _gate_proof(a: Agent, dst: str) -> None:
    """Детерминированное доказательство ГЕЙТА: при невыполненном условии переход
    запрещён (проверка в коде, без LLM)."""
    gate = sm.gate_for(a.state, dst)
    test_flags = {**a._flags(), gate: False} if gate else dict(a._flags())
    ok, reason = sm.can_transition(a.state, dst, test_flags)
    print(f"   🔒 ГЕЙТ: can_transition({a.state}→{dst}) без «{gate}» = {ok}"
          + (f" — {reason}" if reason else ""))


def main() -> None:
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("Нет DEEPSEEK_API_KEY — впишите ключ в .env")
    # ВАЖНО: демо пишет в ОТДЕЛЬНУЮ БД, чтобы не затирать данные веба (day15.db).
    db = os.environ.get("DEEPSEEK_DB", "day15_demo.db")
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    store = Store(db)
    client = LLMClient(os.environ["DEEPSEEK_API_KEY"])
    u = store.get_or_create_user("CLI-Демо")
    sid = store.create_session(u["id"], "auth0-lifecycle")
    a = Agent(client, store, sid, user_name=u["name"], model=model)

    print("=" * 76)
    print("ЭТАПЫ:", " → ".join(sm.TASK_STATES))
    print("ГЕЙТЫ:", ", ".join(f"{x}→{y}: {g}" for (x, y), g in sm.GATES.items()))
    print("=" * 76)

    # Доходим до этапа ПЛАН (по пути IGA-команда отрабатывает строго по очереди).
    _drive_to(a, "plan")

    print("\n" + "#" * 76)
    print("# КОНТРОЛЬ ГЕЙТА plan_approved: без утверждения плана в implementation")
    print("# перейти НЕЛЬЗЯ (проверка контролируемого перехода в коде).")
    print("#" * 76)
    if a.state == "plan":
        _gate_proof(a, "implementation")
    else:
        print(f"   (этап: {a.state})")

    print("\n" + "#" * 76)
    print("# УТВЕРЖДАЕМ план → гейт открывается → реализация (impl_sso → impl_iga)")
    print("#" * 76)
    _drive_to(a, "testing")   # утверждение плана + реализация (ответы из _ANSWERS)

    print("\n" + "#" * 76)
    print("# ВЛАДЕНИЕ + ВОЗВРАТ С СЕРЕДИНЫ: меняем СТЕК на этапе testing. Стек")
    print("# принадлежит app_intake → агент вернёт туда, поправит и АВТО-проиграет")
    print("# промежуточные этапы обратно (план под новый стек требует переутверждения).")
    print("#" * 76)
    print(f"   (стек до смены: {a.working.spec().get('stack')}, этап: {a.state})")
    _turn(a, "Слушай, а давай сменим стек на Django вместо FastAPI.")
    # возврат + переутверждение плана под новый стек → снова к testing
    _drive_to(a, "testing")
    print(f"   (стек после: {a.working.spec().get('stack')}, этап: {a.state}, "
          f"детур: {a._detour_return()})")

    # Доходим до РЕВЬЮ БЕЗОПАСНОСТИ.
    _drive_to(a, "security_review")

    print("\n" + "#" * 76)
    print("# КОНТРОЛЬ ГЕЙТА security_passed: финал без вердикта NIST PASS нельзя.")
    print("#" * 76)
    if a.state == "security_review":
        _gate_proof(a, "support")
    else:
        print(f"   (этап: {a.state})")

    print("\n" + "#" * 76)
    print("# РЕВЬЮ ПО NIST → вердикт PASS открывает security_passed → support → done")
    print("#" * 76)
    _drive_to(a, "done")

    print(f"\nЭтап сейчас: {a.state}. Флаги-гейты: {a._flags()}")
    print(f"Чат сохранён в БД «{db}» (session {sid}).")
    print(f"Посмотреть в вебе: DEEPSEEK_DB={db} uvicorn web:app --reload")
    store.close()


if __name__ == "__main__":
    main()
