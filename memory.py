#!/usr/bin/env python3
"""Слой памяти (День 13) — память Auth0-агента + ПРОФИЛЬ + промпты ЭТАПОВ задачи.

Слои:
  • 🟣 БАЗА ЗНАНИЙ (kb)     — знания об Auth0 (протоколы, настройки, ошибки, правила,
    provisioning). Общая, наполняется в режиме обучения;
  • 🟡 ДАННЫЕ ЗАДАЧИ (working) — спецификация подключения (тип приложения, стек,
    формат, способ provisioning), шаги, решения, проблемы;
  • 🟢 ДИАЛОГ (short-term)  — последние N реплик;
  • 🔵 ПРОФИЛЬ (profile.py) — предпочтения пользователя; в КАЖДЫЙ запрос.

Запрос собирается с учётом ЭТАПА task state machine (statemachine.py): на каждом
этапе свой блок-инструкция (что спросить / что выдать) и своё «ожидаемое
действие». В режиме обучения (ортогонален этапу) вместо этапа — наполнение базы.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import invariants as inv
import profile as prof
import statemachine as sm
from llm_client import LLMClient
from strategies import _parse_obj, _tail

KB_KINDS = ("protocol", "setting", "error", "rule", "provisioning")
WORK_KINDS = ("spec", "step", "decision", "issue", "gate", "subidx",
              "result", "detour")
# gate — флаги гейтов; subidx — индекс под-агента на multi-агентном этапе;
# result — итог этапа (summary из статуса агента, общий контекст для всех);
# detour — return_stage: куда вернуться после правки раннего решения
SPEC_KEYS = ("app_kind", "docs", "stack", "app_format", "provisioning_method",
             "access_model")

# Техническая метка: агент ставит её в конце ответа, когда пользователь СОГЛАСИЛСЯ
# перейти к следующему этапу (на любом языке). Код ловит метку → делает переход и
# вырезает её из текста. Так статус двигает сам агент, а не парсинг слов пользователя.
ADVANCE_MARKER = "[[ADVANCE]]"
_MARKER_RE = re.compile(r"\s*\[\[\s*ADVANCE\s*\]\]\s*", flags=re.IGNORECASE)


def has_advance_marker(text: str) -> bool:
    return bool(_MARKER_RE.search(text or ""))


def strip_advance_marker(text: str) -> str:
    return _MARKER_RE.sub("", text or "").strip()


# Этап определяет САМ агент: в начале каждого ответа он ставит метку <<STAGE:id>>,
# отражающую текущий этап (после обработки реплики пользователя). Код извлекает её
# и двигает автомат — то есть статус берётся из ОТВЕТА АГЕНТА, а не из слов юзера.
_STAGE_TAG_RE = re.compile(r"<<\s*STAGE\s*:\s*([a-zA-Z_]+)\s*>>", flags=re.IGNORECASE)


def parse_stage_tag(text: str) -> str | None:
    m = _STAGE_TAG_RE.search(text or "")
    return m.group(1).lower() if m else None


def strip_stage_tag(text: str) -> str:
    return _STAGE_TAG_RE.sub("", text or "").strip()


# СТАТУС ЭТАПА (день 15). В конце ответа агент выдаёт строку
#   @@STATUS {"state":"working|done|revisit|blocked","owner":<этап|null>,
#             "summary":"итог этапа","ask":<вопрос|null>}
# Оркестратор управляет переходами ИМЕННО по этому статусу (а не по словам юзера).
# Статус вырезается из видимого текста.
_STATUS_MARK = "@@STATUS"


def parse_status(text: str) -> dict | None:
    """JSON-статус из конца ответа агента (берём последнюю метку)."""
    if not text:
        return None
    idx = text.rfind(_STATUS_MARK)
    if idx < 0:
        return None
    return _parse_obj(text[idx + len(_STATUS_MARK):])


def strip_status(text: str) -> str:
    """Видимый текст ответа без хвоста-статуса (всё до метки)."""
    if not text:
        return ""
    idx = text.rfind(_STATUS_MARK)
    return (text[:idx] if idx >= 0 else text).strip()


@dataclass
class MemoryItem:
    layer: str          # 'kb' | 'working'
    kind: str
    key: str
    value: str
    via: str = ""

    def slot(self) -> tuple[str, str, str]:
        return (self.layer, self.kind, self.key)

    def to_dict(self) -> dict:
        return {"layer": self.layer, "kind": self.kind, "key": self.key,
                "value": self.value, "via": self.via}


@dataclass
class MemorySnapshot:
    kb: list[MemoryItem]
    working: list[MemoryItem]
    short_term: list[dict]
    profile: list


@dataclass
class RouteDecision:
    profile: list = field(default_factory=list)
    kb: list[MemoryItem] = field(default_factory=list)
    working: list[MemoryItem] = field(default_factory=list)
    advance: bool = False     # пользователь готов к следующему этапу (явно/неявно)
    usage: dict = field(default_factory=dict)
    raw: dict | None = None

    def to_dict(self) -> dict:
        return {"profile": [i.to_dict() for i in self.profile],
                "kb": [i.to_dict() for i in self.kb],
                "working": [i.to_dict() for i in self.working],
                "raw": self.raw}


# --- слои-фасады над Store --------------------------------------------------

class AgentKnowledge:
    def __init__(self, store) -> None:
        self._store = store

    def all(self) -> list[MemoryItem]:
        return [MemoryItem("kb", r["kind"], r["key"], r["value"])
                for r in self._store.kb_all()]

    def upsert(self, items: list[MemoryItem], source_session: str | None = None) -> None:
        for it in items:
            if it.kind in KB_KINDS and it.value.strip():
                self._store.kb_upsert(it.kind, it.key, it.value, source_session)


class WorkingMemory:
    def __init__(self, store, session_id: str, task_id: str) -> None:
        self._store = store
        self.session_id = session_id
        self.task_id = task_id

    def all(self) -> list[MemoryItem]:
        return [MemoryItem("working", r["kind"], r["key"], r["value"])
                for r in self._store.wm_all(self.session_id, self.task_id)]

    def spec(self) -> dict:
        return {i.key: i.value for i in self.all() if i.kind == "spec"}

    def upsert(self, items: list[MemoryItem]) -> None:
        for it in items:
            if it.kind in WORK_KINDS and it.value.strip():
                self._store.wm_upsert(
                    self.session_id, self.task_id, it.kind, it.key, it.value)

    def reset_task(self, new_task_id: str) -> None:
        self.task_id = new_task_id


# --- роутинг: доменные правила (Auth0) --------------------------------------

_APP_KIND = {
    "внешн": "external_service", "сторонн": "external_service",
    "готов сервис": "external_service", "saas": "external_service",
    "чужое прилож": "external_service", "документац": "external_service",
    "своё": "own_app", "свое прилож": "own_app", "собствен": "own_app",
    "сами пис": "own_app", "наш прилож": "own_app", "наше прилож": "own_app",
    "свой код": "own_app", "сами написал": "own_app",
}
_APP_FORMAT = {
    "командн": "cli", "cli": "cli", "консол": "cli", "терминал": "cli",
    "десктоп": "desktop", "desktop": "desktop", "настольн": "desktop",
    "веб": "web", "web": "web", "сайт": "web", "браузер": "web", "spa": "web",
    "мобильн": "mobile", "android": "mobile", "ios": "mobile", "телефон": "mobile",
}
_STACK = {
    "python": "Python", "django": "Django", "flask": "Flask", "fastapi": "FastAPI",
    "node": "Node.js", "express": "Express", "java": "Java", "spring": "Spring",
    "kotlin": "Kotlin", "go": "Go", "golang": "Go", ".net": ".NET", "dotnet": ".NET",
    "c#": "C#", "php": "PHP", "laravel": "Laravel", "ruby": "Ruby", "rails": "Rails",
    "react": "React", "angular": "Angular", "vue": "Vue", "next": "Next.js",
    "swift": "Swift", "flutter": "Flutter",
    "rust": "Rust", "actix": "Rust (Actix)", "axum": "Rust (Axum)",
    "c++": "C++", "cpp": "C++", "scala": "Scala", "elixir": "Elixir",
    "phoenix": "Elixir (Phoenix)", "deno": "Deno", "bun": "Bun",
    "nestjs": "NestJS", "symfony": "Symfony (PHP)", "dart": "Dart",
    "perl": "Perl", "clojure": "Clojure", "erlang": "Erlang",
    "haskell": "Haskell",
    # мобильные платформы (часто их называют вместо «языка/стека»)
    "андроид": "Android", "android": "Android", "айос": "iOS", "ios": "iOS",
    "айфон": "iOS", "react native": "React Native", "xamarin": "Xamarin",
    # русские/транслитные написания (иначе «на питоне», «джаве» не ловятся)
    "джаваскрипт": "JavaScript", "javascript": "JavaScript", "питон": "Python",
    "джанго": "Django", "фласк": "Flask", "джав": "Java", "котлин": "Kotlin",
    "голанг": "Go", "нода": "Node.js", "ноде": "Node.js", "дотнет": ".NET",
    "си шарп": "C#", "сишарп": "C#", "пхп": "PHP", "руби": "Ruby",
    "реакт": "React", "ангуляр": "Angular", "вью": "Vue", "свифт": "Swift",
    "флаттер": "Flutter", "спринг": "Spring",
    "руст": "Rust", "актикс": "Rust (Actix)", "аксум": "Rust (Axum)",
    "эликсир": "Elixir", "кложур": "Clojure", "эрланг": "Erlang",
    "хаскел": "Haskell", "симфони": "Symfony (PHP)",
}
_PROVISIONING = {
    "jit": "JIT (Just-in-Time)", "just-in-time": "JIT (Just-in-Time)",
    "just in time": "JIT (Just-in-Time)", "при первом входе": "JIT (Just-in-Time)",
    "автоматически при вход": "JIT (Just-in-Time)",
    "scim": "SCIM", "ским": "SCIM",
    "api": "Management API", "через апи": "Management API",
    "management api": "Management API",
    "вручну": "вручную", "руками": "вручную", "manual": "вручную",
    "импорт": "вручную", "csv": "вручную", "загруз": "вручную",
}
# Модель доступа (IGA) — выбор пользователя на этапе access_model.
_ACCESS_MODEL = {
    # «комбинированная» проверяем ПЕРВОЙ — иначе в строке «RBAC + Orgs + Groups»
    # сработает rbac и потеряется смысл «комбинированная»
    "комбинир": "Комбинированная (RBAC + Organizations + Groups)",
    "combined": "Комбинированная (RBAC + Organizations + Groups)",
    "смешан": "Комбинированная (RBAC + Organizations + Groups)",
    "rbac": "RBAC (роли + permissions)", "роли": "RBAC (роли + permissions)",
    "ролев": "RBAC (роли + permissions)", "роль": "RBAC (роли + permissions)",
    "organization": "Organizations (мультитенант)", "организац": "Organizations (мультитенант)",
    "мультитенант": "Organizations (мультитенант)", "b2b": "Organizations (мультитенант)",
    "groups": "Groups", "группы": "Groups", "групп": "Groups",
    "abac": "ABAC (атрибуты/Actions)", "атрибут": "ABAC (атрибуты/Actions)",
    "без ролей": "плоская (без ролей)", "не нужны роли": "плоская (без ролей)",
    "плоск": "плоская (без ролей)", "одна роль": "плоская (без ролей)",
}
# Явный выбор модели доступа vs. упоминание понятий в ответах интервью.
_ACCESS_CHOICE_RE = re.compile(
    r"(давай|хочу|выбира|выбер|будем|использу|нужен|нужна|нужно|сделай|"
    r"берём|берем|ставим|пусть будет|остановимся на|остановлюсь на|"
    r"go with|let.?s use|\buse\b)", flags=re.IGNORECASE | re.UNICODE)
_ACCESS_NEG_RE = re.compile(
    r"(не нуж|не надо|не требу|не хочу|не будем|без этого|не актуальн)",
    flags=re.IGNORECASE | re.UNICODE)
_URL_RE = re.compile(r"https?://\S+", flags=re.IGNORECASE)
_ISSUE_RE = re.compile(r"(ошибк\w*|error|не работает|invalid|unauthorized|"
                       r"mismatch|denied|\b4\d\d\b|\b5\d\d\b)",
                       flags=re.IGNORECASE | re.UNICODE)


def _find(low: str, table: dict):
    for kw, val in table.items():
        if kw in low:
            return val
    return None


def _find_stack(low: str):
    """Стек ищем с границей слова СЛЕВА (чтобы «rust» не ловился в «trust», «bun» в
    «bundle»), но суффикс открыт справа — иначе русские словоформы «питоне»,
    «джанго» не поймаются по ключам «питон»/«джанг». Спецсимвольные ключи
    («c++», «c#», «.net») сравниваем как подстроку."""
    for kw, val in _STACK.items():
        if not kw[0].isalnum():
            if kw in low:                       # «c++», «c#», «.net» — как подстрока
                return val
        elif kw.isascii() and len(kw) <= 3:
            # короткие латинские ключи (go, bun, ios) — обе границы, иначе ловятся
            # в «google», «bundle», «kiosk»
            if re.search(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", low):
                return val
        elif re.search(r"(?<!\w)" + re.escape(kw), low):
            return val
    return None


def route_rules(state: str, user_text: str) -> list[MemoryItem]:
    """Дёшево, без токенов: данные задачи по ключевым словам — по этапам (чтобы
    общие слова вроде «api»/«документация» не перезаписывали выбор позже)."""
    low = user_text.lower()
    items: list[MemoryItem] = []
    # ВЛАДЕНИЕ (день 15): СТЕК принадлежит этапу app_intake. Ловим его ТОЛЬКО на
    # этом этапе — иначе пользователь «менял» бы стек на testing/IGA, минуя возврат
    # к владельцу. Сменить стек можно, лишь вернувшись на app_intake (см. detour).
    if state == "app_intake":
        st = _find_stack(low)
        if st:
            items.append(MemoryItem("working", "spec", "stack", st, via="rule"))
        ak = _find(low, _APP_KIND)
        fmt = _find(low, _APP_FORMAT)
        url = _URL_RE.search(user_text)
        # эвристика типа: ссылка на доки → внешний сервис; назвал стек ИЛИ ФОРМАТ
        # своего приложения (cli/web/desktop/mobile) → собственное приложение.
        # Формат тоже описывает СВОЁ приложение, а не чужой SaaS, поэтому его
        # достаточно, чтобы не застрять на app_intake без app_kind.
        if not ak:
            if url:
                ak = "external_service"
            elif st or fmt:
                ak = "own_app"
        if ak:
            items.append(MemoryItem("working", "spec", "app_kind", ak, via="rule"))
        if fmt:
            items.append(MemoryItem("working", "spec", "app_format", fmt, via="rule"))
        if url:
            items.append(MemoryItem("working", "spec", "docs", url.group(0), via="rule"))
    elif state == "access_model":
        # Модель фиксируем ТОЛЬКО при явном ВЫБОРЕ пользователя («давай RBAC»,
        # «нужна комбинированная»), а не из любого упоминания слов «роли/группы»
        # в ответах интервью, и НЕ при отрицании («мультитенантность не нужна»).
        # Иначе гейт access_chosen откроется преждевременно, минуя IGA-агентов.
        if _ACCESS_CHOICE_RE.search(low) and not _ACCESS_NEG_RE.search(low):
            v = _find(low, _ACCESS_MODEL)
            if v:
                items.append(MemoryItem("working", "spec", "access_model", v, via="rule"))
    elif state == "provisioning":
        v = _find(low, _PROVISIONING)
        if v:
            items.append(MemoryItem("working", "spec", "provisioning_method", v, via="rule"))
    elif state in ("setup", "testing", "implementation") and _ISSUE_RE.search(user_text):
        snip = user_text.strip().rstrip(".")[:120]
        items.append(MemoryItem("working", "issue",
                                "issue_" + str(abs(hash(snip)) % 10000), snip, via="rule"))
    return items


# Подтверждения агента: «Выбран способ: JIT», «Тип приложения: собственное» — это
# надёжный сигнал решения. Ловим узким паттерном (а не любым упоминанием опций).
_CONFIRM_PROV = re.compile(
    r"(?:выбран\w*|выбрали|зафиксир\w*|итог\w*|способ\s+(?:добавлен\w*|"
    r"provision\w*)|метод\w*)[^.\n]{0,45}?"
    r"(jit|just[\s-]?in[\s-]?time|scim|ским|management api|через апи|\bapi\b|"
    r"вручн\w*|manual)", flags=re.IGNORECASE | re.UNICODE)
_CONFIRM_KIND = re.compile(
    r"(?:тип\s+приложени\w*|приложение)[^.\n]{0,35}?"
    r"(собствен\w*|сво[ёе]|внешн\w*|сторонн\w*)",
    flags=re.IGNORECASE | re.UNICODE)


def _map_prov(tok: str) -> str | None:
    t = tok.lower()
    if "jit" in t or "just" in t:
        return "JIT (Just-in-Time)"
    if "scim" in t or "ским" in t:
        return "SCIM"
    if "api" in t:
        return "Management API"
    if "вручн" in t or "manual" in t:
        return "вручную"
    return None


def confirm_rules(assistant_text: str) -> list[MemoryItem]:
    """Захват решений из ПОДТВЕРЖДЕНИЯ агента (чтобы автомат не отставал от текста)."""
    items: list[MemoryItem] = []
    m = _CONFIRM_PROV.search(assistant_text or "")
    if m:
        v = _map_prov(m.group(1))
        if v:
            items.append(MemoryItem("working", "spec", "provisioning_method", v, via="confirm"))
    m = _CONFIRM_KIND.search(assistant_text or "")
    if m:
        g = m.group(1).lower()
        v = "external_service" if ("внеш" in g or "сторон" in g) else "own_app"
        items.append(MemoryItem("working", "spec", "app_kind", v, via="confirm"))
    return items


# --- роутинг: LLM (профиль всегда + домен по состоянию) ---------------------

def _router_sys(training: bool, state: str) -> dict:
    base = ('Ты — роутер памяти Auth0-ассистента. Верни JSON. ВСЕГДА секция '
            '"profile" — что нового о ПРЕДПОЧТЕНИЯХ пользователя (kind: skill, '
            "style, format, constraint, region; только из реплики пользователя).\n")
    if training:
        extra = ('Плюс секция "kb" — знания об Auth0 (kind: protocol, setting, '
                 "error, rule, provisioning; key — короткий слаг).")
    else:
        cur, nxt = sm.describe(state), sm.describe(sm.next_state(state))
        extra = ('Плюс секция "working" — данные задачи подключения (kind: spec, '
                 "step, decision, issue; для spec key из: app_kind, docs, stack, "
                 "app_format, provisioning_method, access_model). ОБЯЗАТЕЛЬНО фиксируй "
                 "ВЫБОР: app_kind (external_service|own_app), access_model (выбранная "
                 "модель доступа IGA: RBAC/Organizations/Groups/ABAC/плоская), "
                 "provisioning_method (JIT|"
                 "SCIM|Management API|вручную), stack, app_format — даже если "
                 "сказано своими словами или это подтвердил ассистент в ответе.\n"
                 f'Плюс булево поле "advance" (этап «{cur}» → «{nxt}»). Будь '
                 'КОНСЕРВАТИВЕН. Ставь "advance": true ТОЛЬКО если пользователь в '
                 "последней реплике ЯВНО согласился двигаться дальше (да, ок, "
                 "конечно, yes, ja, si, oui) ИЛИ прямо попросил перейти/продолжить "
                 "(«дальше», «что дальше», «поехали», «перейдём»). Во ВСЕХ остальных "
                 'случаях "advance": false — если он сообщает или МЕНЯЕТ данные '
                 f"(стек/формат/тип), задаёт уточняющий вопрос (даже про «{nxt}»), "
                 "сомневается, возражает, просит подождать или просто общается. "
                 "Сомневаешься — ставь false.")
    return {"role": "system",
            "content": base + extra + " key — короткий слаг на латинице. "
                                       "Ничего не выдумывай. Без markdown."}


def _valid(data: dict, section: str, layer: str, kinds: tuple) -> list[MemoryItem]:
    out: list[MemoryItem] = []
    for raw in (data.get(section) or []):
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind", "")).strip()
        key = str(raw.get("key", "")).strip()
        value = str(raw.get("value", "")).strip()
        if kind not in kinds or not key or not value:
            continue
        if layer == "working" and kind == "spec" and key not in SPEC_KEYS:
            continue
        out.append(MemoryItem(layer, kind, key, value, via="llm"))
    return out


def route(client: LLMClient, model: str, state: str, training: bool,
          user_text: str, assistant_text: str, kb: list[MemoryItem],
          working: list[MemoryItem]) -> RouteDecision:
    """Гибридный роутинг: правила + один LLM-вызов. Профиль — всегда; домен —
    KB (в обучении) или данные задачи (по этапу)."""
    if training or state == "done":
        rule_domain = []
    else:
        # правила по реплике пользователя + захват решений из подтверждения агента
        rule_domain, seen = [], set()
        for it in route_rules(state, user_text) + confirm_rules(assistant_text):
            if it.slot() not in seen:
                seen.add(it.slot())
                rule_domain.append(it)
    rule_profile = prof.profile_rules(user_text)

    usr = {"role": "user",
           "content": (f"Новый обмен:\nПользователь: {user_text}\n"
                       f"Ассистент: {assistant_text}\n\nВерни JSON.")}
    res = client.chat([_router_sys(training, state), usr], model=model, temperature=0.1)
    data = _parse_obj(res.content) or {}

    taken_p = {i.slot() for i in rule_profile}
    profile_items = list(rule_profile)
    for it in prof.parse_llm_profile(data):
        if it.slot() not in taken_p:
            taken_p.add(it.slot())
            profile_items.append(it)

    kb_items, work_items = [], list(rule_domain)
    if training:
        kb_items = _valid(data, "kb", "kb", KB_KINDS)
    else:
        taken_d = {i.slot() for i in rule_domain}
        for it in _valid(data, "working", "working", WORK_KINDS):
            if it.slot() not in taken_d:
                taken_d.add(it.slot())
                work_items.append(it)

    advance = bool(data.get("advance")) if not training else False
    return RouteDecision(profile=profile_items, kb=kb_items, working=work_items,
                         advance=advance, usage=res.usage, raw=(data or None))


# --- сборка промпта: профиль всегда + блок этапа ----------------------------

def _block(title: str, hint: str, items: list[MemoryItem]) -> dict:
    lines = "\n".join(f"- [{i.kind}] {i.key}: {i.value}" for i in items)
    return {"role": "system", "content": f"{title} ({hint}):\n{lines}"}


# Инструкция поведения агента на каждом этапе (что делать СЕЙЧАС).
_STAGE_INSTRUCTION = {
    "app_intake": (
        "Определи ТИП приложения. Спроси, это «внешний сервис с готовой "
        "документацией» или «собственное приложение». Для внешнего — попроси "
        "ссылку на документацию, или файл, или текстовое описание интеграции. Для "
        "собственного — спроси язык/стек и формат (CLI / десктоп / веб / мобильное). "
        "НЕ давай инструкцию по подключению на этом этапе."),
    "provisioning": (
        "Определи, КАК пользователи добавляются в приложение: JIT (Just-in-Time) / "
        "SCIM / Management API / вручную. Коротко поясни различия и помоги выбрать "
        "под их случай. К настройке пока не переходи."),
    "setup": (
        "Дай пошаговую ИНСТРУКЦИЮ ПО ПОДКЛЮЧЕНИЮ/УСТАНОВКЕ под собранные данные "
        "(тип приложения, стек, формат, способ provisioning), опираясь на базу "
        "знаний. Для внешнего сервиса — по его документации. Для собственного — "
        "настройка приложения в Auth0 + код/конфиг под стек."),
    "testing": (
        "Дай советы по ПРОВЕРКЕ подключения: что протестировать (вход/логаут, "
        "получение и валидация токена, нужные атрибуты/claims, добавление "
        "пользователя выбранным способом), как понять, что всё работает."),
    "support": (
        "Дай рекомендации по ПОДДЕРЖКЕ в будущем: замена/ротация сертификатов и "
        "секретов, добавление новых атрибутов/claims, мониторинг логов, обновление "
        "SDK, продление и проверка истечения сертификатов."),
    "done": ("Подключение завершено. Подведи краткий итог: что подключили, тип "
             "приложения, способ provisioning, ключевые следующие шаги."),
}

_TRAINING_BLOCK = {
    "role": "system",
    "content": ("РЕЖИМ ОБУЧЕНИЯ. Пользователь передаёт знания об Auth0 — кратко "
                "подтверди, что усвоил (протокол/настройка/ошибка/правило/"
                "provisioning). Задачу подключения сейчас не двигай."),
}


def _tag_instruction(state: str) -> str:
    """Инструкция: агент сам определяет этап и ставит метку <<STAGE:id>>."""
    ids = " → ".join(sm.TASK_STATES)
    nxt = sm.next_state(state)
    return (
        "\n\n— УПРАВЛЕНИЕ ЭТАПОМ (важно) —\n"
        "В САМОЙ ПЕРВОЙ строке ответа поставь метку формата <<STAGE:id>>, где id — "
        "этап, на котором ты находишься ПОСЛЕ обработки этого сообщения. "
        f"Порядок этапов: {ids}. Если текущий этап «{state}» завершён (всё нужное "
        f"для него собрано и пользователь готов продолжать) — укажи следующий "
        f"id ({nxt}) и веди уже его. Если ещё не завершён — оставь «{state}». "
        "Двигайся строго по порядку, на один этап за раз, без перескоков. "
        "Эту метку пользователь не видит — она нужна системе для статуса.")


def _profile_block(profile_items: list) -> dict:
    have = {i.kind for i in profile_items}
    miss = [f for f in sm.REQUIRED_PROFILE if f not in have]
    body = ("ЭТАП ЗНАКОМСТВО (профиль пользователя). Узнай пользователя и собери "
            "недостающее (" + (", ".join(miss) or "всё собрано") + "). Если "
            "пользователь не хочет анкету — не настаивай. Анкета:\n"
            + prof.onboarding_questions())
    return {"role": "system", "content": body + _tag_instruction("profile")}


def _stage_block(state: str, profile_items: list) -> dict:
    if state == "profile":
        return _profile_block(profile_items)
    step = sm.step_number(state)
    total = sm.total_steps()
    instr = _STAGE_INSTRUCTION.get(state, "")
    body = (
        f"ТЕКУЩИЙ ЭТАП {step}/{total}: {sm.describe(state).upper()} (id: {state}). "
        f"Ожидаемое действие: {sm.expected_action(state)}.\n{instr}\n"
        "Веди только текущий этап. Когда соберёшь всё нужное для него и пользователь "
        "будет готов — констатируй завершение этапа и продолжай следующий (отрази "
        "это меткой ниже). Не перескакивай через этапы.")
    return {"role": "system", "content": body + _tag_instruction(state)}


def build_payload(system_msg: dict, state: str, training: bool,
                  snap: MemorySnapshot, new_user: dict, keep_last: int) -> list[dict]:
    """system → 🔵 ПРОФИЛЬ (всегда) → 🟣 база знаний → 🟡 данные задачи →
    блок этапа/обучения → 🟢 диалог(N) → запрос."""
    payload = [system_msg]
    # ⛔ ИНВАРИАНТЫ — в КАЖДЫЙ запрос на любом этапе (день 14), сразу после system
    payload.append(inv.invariants_block())
    pb = prof.profile_block(snap.profile)
    if pb:
        payload.append(pb)
    if snap.kb and (training or state in ("setup", "testing", "support", "done")):
        payload.append(_block("🟣 БАЗА ЗНАНИЙ Auth0",
                              "чему агент обучен; опирайся", snap.kb))
    if snap.working and not training:
        spec_items = [i for i in snap.working if i.kind in ("spec", "issue")]
        if spec_items:
            payload.append(_block("🟡 ДАННЫЕ ЗАДАЧИ",
                                  "что уже собрано по подключению", spec_items))
        # 🧩 РЕШЕНИЯ ПО ЭТАПАМ — итоги предыдущих этапов (общий контекст). Идёт в
        # КАЖДЫЙ запрос: агент видит, что уже решено, и продолжает ЕДИНЫЙ диалог,
        # а не начинает с нуля (день 15).
        results = [i for i in snap.working if i.kind == "result"]
        if results:
            payload.append(_block("🧩 РЕШЕНИЯ ПО ЭТАПАМ",
                                  "итоги предыдущих этапов; опирайся, не противоречь",
                                  results))

    # история диалога — ДО блока этапа: так инструкция этапа оказывается ближе к
    # вопросу (recency) и перевешивает «инерцию» прошлых реплик, где агент мог
    # убежать вперёд.
    payload.extend(_tail(snap.short_term, keep_last))

    # Мультиагент: этапом управляет ОРКЕСТРАТОР, а специализированный системный
    # промпт этапа приходит как system_msg — отдельный self-tag блок не нужен.
    if training:
        payload.append(_TRAINING_BLOCK)

    payload.append(new_user)
    return payload
