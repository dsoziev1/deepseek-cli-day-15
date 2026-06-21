#!/usr/bin/env python3
"""Task State Machine (День 15) — КОНТРОЛИРУЕМЫЕ переходы состояний.

Жизненный цикл подключения к Auth0 с расширенной командой агентов и ЯВНЫМИ,
контролируемыми переходами. У задачи:
  • конечный набор состояний (этапов);
  • ЯВНАЯ таблица разрешённых переходов (ALLOWED) — не любой переход возможен;
  • ГЕЙТЫ (GATES) — условия (флаги), без которых переход вперёд запрещён.

Нельзя «перепрыгнуть» этап: можно двигаться только по разрешённым рёбрам, и только
если выполнен гейт. Примеры (как в ТЗ):
  • нельзя в implementation, пока план не УТВЕРЖДЁН (gate plan_approved);
  • нельзя в support/done, пока не пройдена ВАЛИДАЦИЯ (testing) и БЕЗОПАСНОСТЬ
    по NIST (gate security_passed);
  • нельзя в provisioning, пока не ВЫБРАНА модель доступа IGA (gate access_chosen).

Состояние и флаги-гейты хранятся в БД (рабочая память) → корректное продолжение
после паузы.
"""

from __future__ import annotations

TASK_STATES = (
    "profile",          # знакомство / профиль
    "app_intake",       # тип приложения
    "access_model",     # IGA: нужны ли роли/группы → модель доступа
    "provisioning",     # как пользователи добавляются (JIT/SCIM/API/вручную)
    "plan",             # план реализации (требует утверждения)
    "implementation",   # реализация: SSO + IGA
    "testing",          # тестирование разных аспектов
    "security_review",  # ревью безопасности по NIST
    "support",          # поддержка
    "done",             # завершено
)

# Этапы, где работает НЕСКОЛЬКО агентов (под-маршрутизация оркестратором).
SUB_STAGES = ("access_model", "implementation", "testing")

# ЯВНАЯ таблица разрешённых переходов (ребро = можно перейти). Включает возвраты
# назад и спец-ребро security_review→implementation (доработка при FAIL по NIST).
ALLOWED = {
    "profile": {"app_intake"},
    "app_intake": {"profile", "access_model"},
    "access_model": {"app_intake", "provisioning"},
    "provisioning": {"access_model", "plan"},
    "plan": {"provisioning", "implementation"},
    "implementation": {"plan", "testing"},
    "testing": {"implementation", "security_review"},
    "security_review": {"testing", "implementation", "support"},
    "support": {"security_review", "done"},
    "done": {"support"},
}

# ГЕЙТЫ: (откуда, куда) -> имя флага, который должен быть True для перехода.
GATES = {
    ("access_model", "provisioning"): "access_chosen",
    ("plan", "implementation"): "plan_approved",
    ("security_review", "support"): "security_passed",
}

GATE_REASON = {
    "access_chosen": "сначала нужно ВЫБРАТЬ модель доступа (IGA): роли/группы/RBAC.",
    "plan_approved": "сначала нужно УТВЕРДИТЬ план реализации.",
    "security_passed": "сначала нужно пройти ревью безопасности по NIST "
                       "(вердикт PASS).",
}

# ВЛАДЕНИЕ (день 15): каждое решение принадлежит ОДНОМУ этапу-владельцу. Изменить
# его можно ТОЛЬКО вернувшись на этот этап (не «на лету» где попало). Поле spec →
# этап, который им владеет.
FIELD_OWNER = {
    "app_kind": "app_intake",
    "stack": "app_intake",
    "app_format": "app_intake",
    "docs": "app_intake",
    "access_model": "access_model",
    "provisioning_method": "provisioning",
}

# Что РЕШАЕТ каждый этап (для промпта агента: «это твоё, остальное — не трогай»).
STAGE_OWNS = {
    "app_intake": "тип приложения, технологический стек, формат (CLI/веб/…)",
    "access_model": "модель доступа IGA (RBAC / Organizations / Groups / ABAC / плоская)",
    "provisioning": "способ добавления пользователей (JIT / SCIM / Management API / вручную)",
    "plan": "план реализации (состав и порядок шагов)",
}


def owner_of_field(field: str) -> str | None:
    """Этап-владелец поля spec (где это решение можно менять)."""
    return FIELD_OWNER.get(field)


def is_before(a: str, b: str) -> bool:
    """Этап a строго РАНЬШЕ b по порядку жизненного цикла."""
    return 0 <= _idx(a) < _idx(b)

STAGE = {
    "profile": ("Профиль", "узнать пользователя (роль/стиль/формат)"),
    "app_intake": ("Тип приложения",
                   "внешний сервис с докой ИЛИ своё (стек + формат)"),
    "access_model": ("Модель доступа (IGA)",
                     "решить, нужны ли роли/группы, и выбрать модель доступа"),
    "provisioning": ("Добавление пользователей", "JIT / SCIM / API / вручную"),
    "plan": ("План реализации", "согласовать и УТВЕРДИТЬ план"),
    "implementation": ("Реализация", "настроить SSO и IGA (роли/permissions)"),
    "testing": ("Тестирование", "проверить вход/токены/доступы"),
    "security_review": ("Ревью безопасности (NIST)",
                        "проверить решение по стандарту NIST (PASS/FAIL)"),
    "support": ("Поддержка", "сопровождение: сертификаты/атрибуты/мониторинг"),
    "done": ("Завершено", "—"),
}


# Этапы-«советы» (выдают контент, не собирают обязательные поля). Вперёд с них —
# по решению оркестратора/гейту, не по автозаполнению данных.
ADVICE_STATES = ("plan", "implementation", "testing", "security_review",
                 "support", "done")
REQUIRED_PROFILE = ("skill", "style", "format")


def stage_missing(state: str, spec: dict, profile_kinds) -> list[str]:
    """Каких обязательных данных не хватает на этапе-СБОРА (для перехода вперёд)."""
    if state == "profile":
        have = set(profile_kinds)
        return [f for f in REQUIRED_PROFILE if f not in have]
    if state == "app_intake":
        kind = spec.get("app_kind")
        if not kind:
            return ["app_kind"]
        miss = []
        if kind == "external_service" and not spec.get("docs"):
            miss.append("docs")
        if kind == "own_app":
            if not spec.get("stack"):
                miss.append("stack")
            if not spec.get("app_format"):
                miss.append("app_format")
        return miss
    if state == "access_model":
        return [] if spec.get("access_model") else ["access_model"]
    if state == "provisioning":
        return [] if spec.get("provisioning_method") else ["provisioning_method"]
    return []


def stage_data_ready(state: str, spec: dict, profile_kinds) -> bool:
    if state in ADVICE_STATES:
        return True
    return not stage_missing(state, spec, profile_kinds)


def _idx(s: str) -> int:
    return TASK_STATES.index(s) if s in TASK_STATES else -1


def next_state(s: str) -> str:
    i = _idx(s)
    return TASK_STATES[i + 1] if 0 <= i < len(TASK_STATES) - 1 else s


def prev_state(s: str) -> str:
    i = _idx(s)
    return TASK_STATES[i - 1] if i > 0 else s


def step_number(state: str) -> int:
    return _idx(state) + 1


def total_steps() -> int:
    return len(TASK_STATES)


def describe(state: str) -> str:
    return STAGE.get(state, (state, ""))[0]


def expected_action(state: str) -> str:
    return STAGE.get(state, ("", ""))[1]


def gate_for(src: str, dst: str) -> str | None:
    return GATES.get((src, dst))


def can_transition(src: str, dst: str, flags: dict | None = None) -> tuple[bool, str]:
    """Разрешён ли переход src→dst. Возвращает (можно, причина_отказа).
    Контроль двойной: (1) ребро должно быть в ALLOWED; (2) гейт выполнен."""
    if dst == src:
        return False, "это текущий этап"
    if dst not in ALLOWED.get(src, set()):
        return False, (f"переход «{describe(src)}» → «{describe(dst)}» не разрешён "
                       "(нельзя перепрыгивать этапы)")
    gate = GATES.get((src, dst))
    if gate and not (flags or {}).get(gate):
        return False, GATE_REASON.get(gate, f"не выполнено условие: {gate}")
    return True, ""


def step_toward(current: str, target: str, flags: dict | None = None) -> str:
    """Один разрешённый шаг от current в сторону target (без перескоков и с учётом
    гейтов). Если прямой переход нельзя — остаёмся на месте."""
    if target == current:
        return current
    ok, _ = can_transition(current, target, flags)
    if ok:
        return target
    # target несоседний/запрещён — пробуем шагнуть в его сторону по индексу
    i, j = _idx(current), _idx(target)
    if i >= 0 and j >= 0:
        cand = TASK_STATES[i + (1 if j > i else -1)]
        ok2, _ = can_transition(current, cand, flags)
        if ok2:
            return cand
    return current
