#!/usr/bin/env python3
"""Слой 2 — Agent: Auth0-ассистент с task state machine и профилем (День 13).

Подключение к Auth0 ведётся как формализованная задача — конечный автомат
(statemachine.py): profile → app_intake → provisioning → setup → testing →
support → done. У задачи всегда есть ЭТАП, ТЕКУЩИЙ ШАГ (номер) и ОЖИДАЕМОЕ
ДЕЙСТВИЕ. Переходы ЖЁСТКИЕ (только на соседний этап, ±1): вперёд — автоматически,
когда данные этапа собраны (или пользователь говорит «дальше» на этапах-советах);
назад — методом back(). Этап хранится в БД → после перезапуска агент продолжает
с того же места без повторных объяснений.

Поверх — персонализация (профиль, profile.py) и режим обучения базы знаний
(ортогонален этапу: задача ставится на паузу).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import invariants as inv
import memory as mem
import statemachine as sm
import tokens as tok
from llm_client import LLMClient
from agents import STAGE_AGENTS, Orchestrator, stage_system_prompt
from memory import AgentKnowledge, MemorySnapshot, MemoryItem, WorkingMemory
from profile import UserProfile, infer_from_history
from store import Store

# День 15: переходы и гейты управляются СТАТУСОМ агента (@@STATUS), а НЕ
# вычленением слов из реплики пользователя. Поэтому прежних регулярок-«детекторов»
# одобрения плана / NIST-вердикта / готовности больше нет — их заменил статус.

SYSTEM_PROMPT = (
    "Ты — ассистент-эксперт по подключению и настройке приложений в Auth0. Ты "
    "ведёшь пользователя по этапам: профиль → тип приложения → способ добавления "
    "пользователей → подключение → тестирование → поддержка. Опирайся на БАЗУ "
    "ЗНАНИЙ и ОБЯЗАТЕЛЬНО подстраивайся под ПРОФИЛЬ пользователя. Строго следуй "
    "блоку текущего этапа и не перескакивай этапы."
)


@dataclass
class TurnResult:
    reply: str
    message_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    cumulative_prompt: int
    cumulative_completion: int
    cumulative_cost: float
    keep_last: int
    payload_estimate: int
    sent_messages: int
    # состояние задачи
    state: str
    prev_state: str
    transitioned: bool
    step: int
    total_steps: int
    expected_action: str
    stage_missing: list
    training: bool
    # память
    profile_count: int
    kb_count: int
    working_count: int
    short_count: int
    route: dict
    route_tokens: int
    route_cost: float
    active_task_id: str
    # мультиагент: кто ответил и что решил оркестратор
    handled_by: str = ""
    orchestrator_stage: str = ""
    orchestrator_tokens: int = 0
    # день 15: гейты/контролируемые переходы и инварианты
    gate_block: str = ""             # причина отказа в переходе (гейт/недопустимый)
    flags: dict = field(default_factory=dict)
    invariant_violations: list = field(default_factory=list)
    # день 15: возврат к раннему этапу (детур) и авто-проигрывание промежуточных
    agent_status: str = "working"    # статус агента этапа: working/done/revisit/blocked
    detour_return: str = ""          # этап, куда вернёмся после правки (если активен детур)
    auto_replayed: list = field(default_factory=list)  # [{stage, reply, state}] — возврат
    advanced_chain: list = field(default_factory=list)  # [{stage,...}] — автопереход вперёд


class Agent:
    """Auth0-ассистент: task state machine + профиль + база знаний."""

    def __init__(self, client: LLMClient, store: Store, session_id: str,
                 user_name: str | None = None, system_prompt: str | None = None,
                 model: str = "deepseek-chat", temperature: float = 0.4) -> None:
        self._client = client
        self._store = store
        self.session_id = session_id
        self.user_name = user_name
        self.model = model
        self.temperature = temperature
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.max_context_tokens = tok.context_limit(model)

        meta = store.get_session_meta(session_id) or {}
        self.keep_last = meta.get("keep_last", 8)
        self.active_branch_id = meta.get("active_branch_id")
        self._load_branch()

        self.state = meta.get("state") or "profile"
        self.training = bool(meta.get("training_mode", 0))
        self.active_task_id = meta.get("active_task_id") or session_id
        self.user_id = store.session_owner(session_id)
        self.profile = UserProfile(store, self.user_id)
        self.kb = AgentKnowledge(store)
        self.working = WorkingMemory(store, session_id, self.active_task_id)
        # общий агент-диспетчер: выбирает этап и передаёт ход агенту этапа
        self.orchestrator = Orchestrator(client, model)

        # Известный пользователь (профиль собран/пропущен) не проходит этап profile
        # заново — но дальше по этапам авто-перескок не делаем (сохраняем resume).
        if self.state == "profile" and self._profile_ready():
            self._set_state("app_intake")

        self.cumulative_prompt = 0
        self.cumulative_completion = 0
        self.cumulative_cost = 0.0

    # --- краткосрочная память -------------------------------------------

    def _load_branch(self) -> None:
        history = self._store.branch_messages(self.active_branch_id) \
            if self.active_branch_id else []
        self.messages = [{"role": "system", "content": self.system_prompt}, *history]

    def set_keep_last(self, keep_last: int) -> None:
        self.keep_last = max(1, int(keep_last))
        self._store.update_strategy(self.session_id, "memory", self.keep_last)

    # --- профиль / завершённость этапа ----------------------------------

    def _profile_ready(self) -> bool:
        """Профиль собран (обязательные поля) или пользователь отказался от анкеты."""
        return (not sm.stage_missing("profile", {}, self.profile.kinds())
                or self.profile.is_skipped())

    def _spec(self) -> dict:
        return self.working.spec()

    def _stage_ready(self) -> bool:
        """Данные текущего этапа собраны (для profile — профиль готов/пропущен)."""
        if self.state == "profile":
            return self._profile_ready()
        return sm.stage_data_ready(self.state, self._spec(), self.profile.kinds())

    def stage_missing(self) -> list:
        if self.state == "profile":
            return [] if self._profile_ready() else \
                sm.stage_missing("profile", {}, self.profile.kinds())
        return sm.stage_missing(self.state, self._spec(), self.profile.kinds())

    # --- гейты (контролируемые переходы, день 15) -----------------------

    def _flags(self) -> dict:
        """Флаги-гейты задачи (хранятся в рабочей памяти, kind='gate').

        access_chosen НЕ выводим из факта появления spec access_model: его может
        неявно вписать LLM-роутер по ходу интервью и преждевременно открыть гейт,
        пропустив IGA-агентов. Гейт открывается ЯВНО: при явном выборе модели
        пользователем (правило) или после отработки proposer (см. ask)."""
        f = {}
        for i in self.working.all():
            if i.kind == "gate":
                f[i.key] = (i.value == "1")
        return f

    def set_gate(self, name: str, on: bool = True) -> None:
        self.working.upsert([MemoryItem("working", "gate", name, "1" if on else "0")])

    # детерминированный под-прогресс multi-агентного этапа (день 15): индекс
    # под-агента продвигается сам, не завися от догадок оркестратора.
    def _substep(self, stage: str) -> int:
        for i in self.working.all():
            if i.kind == "subidx" and i.key == stage:
                try:
                    return int(i.value)
                except ValueError:
                    return 0
        return 0

    def _set_substep(self, stage: str, idx: int) -> None:
        self.working.upsert([MemoryItem("working", "subidx", stage, str(idx))])

    # --- машина состояний: КОНТРОЛИРУЕМЫЕ переходы (ALLOWED + GATES) ------

    def _set_state(self, state: str) -> bool:
        """Переход разрешён только по ALLOWED и при выполненном гейте."""
        if state == self.state:
            return False
        ok, _ = sm.can_transition(self.state, state, self._flags())
        if not ok:
            return False
        self.state = state
        self._store.set_state(self.session_id, state)
        if state in sm.SUB_STAGES:      # вошли в multi-агентный этап → с первого под-агента
            self._set_substep(state, 0)
        return True

    def _goto_back(self, target: str) -> bool:
        """Прямой возврат на БОЛЕЕ РАННИЙ этап (детур: правка раннего решения).
        В обход рёбер ALLOWED — но только НАЗАД (вперёд ходим по ALLOWED+GATES)."""
        if target not in sm.TASK_STATES or sm._idx(target) >= sm._idx(self.state):
            return False
        self.state = target
        self._store.set_state(self.session_id, target)
        if target in sm.SUB_STAGES:
            self._set_substep(target, 0)
        return True

    def _open_forward_gate(self, state: str) -> None:
        """Этап завершён (status done) → открыть гейт на его ребре вперёд."""
        g = sm.gate_for(state, sm.next_state(state))
        if g:
            self.set_gate(g, True)

    def _reset_gates_from(self, owner: str) -> None:
        """Правка решения на этапе owner может сделать недействительными гейты
        этого и более поздних этапов — закрываем их (авто-проигрывание откроет
        заново при ревалидации)."""
        oi = sm._idx(owner)
        for (src, _dst), gate in sm.GATES.items():
            if sm._idx(src) >= oi:
                self.set_gate(gate, False)

    # --- итоги этапов (общий контекст) и детур (возврат к раннему этапу) ----

    def _record_result(self, stage: str, summary: str) -> None:
        if summary:
            self.working.upsert(
                [MemoryItem("working", "result", stage, summary[:300])])

    def _result_of(self, stage: str) -> str:
        for i in self.working.all():
            if i.kind == "result" and i.key == stage:
                return i.value
        return ""

    def _detour_return(self) -> str | None:
        for i in self.working.all():
            if (i.kind == "detour" and i.key == "return_stage"
                    and i.value in sm.TASK_STATES):
                return i.value
        return None

    def _set_detour(self, return_stage: str) -> None:
        self.working.upsert(
            [MemoryItem("working", "detour", "return_stage", return_stage)])

    def _clear_detour(self) -> None:
        # upsert пропускает пустые значения, поэтому «сброс» = сентинел _none_
        self.working.upsert(
            [MemoryItem("working", "detour", "return_stage", "_none_")])

    def back(self) -> bool:
        """Назад на предыдущий этап (кнопка). Жёстко на −1."""
        return self._set_state(sm.prev_state(self.state))

    def advance(self) -> bool:
        """Вперёд на +1 вручную (кнопка «Далее» = явное согласие). Двигается только
        если данные этапа собраны; перескок невозможен."""
        if self.state != "done" and self._stage_ready():
            return self._set_state(sm.next_state(self.state))
        return False

    def new_task(self) -> str:
        """Новое подключение: чистая рабочая память, этап → profile (профиль
        известного пользователя пропускается автоматически)."""
        task_id = str(uuid.uuid4())
        self.working.reset_task(task_id)
        self.active_task_id = task_id
        self._store.set_active_task(self.session_id, task_id)
        self.state = "profile"
        self._store.set_state(self.session_id, "profile")
        if self._profile_ready():
            self._set_state("app_intake")
        return self.state

    # --- режим обучения (ортогонален этапу) -----------------------------

    def set_training(self, on: bool) -> None:
        self.training = on
        self._store.set_training(self.session_id, on)

    # --- персонализация: способ 2 (анализ истории) ----------------------

    def infer_profile_from_history(self):
        user_msgs = [m["content"] for m in self.messages if m["role"] == "user"]
        items, usage = infer_from_history(self._client, self.model, user_msgs)
        self.profile.upsert(items, source="history")
        if usage:
            u = tok.Usage.from_api(usage)
            self.cumulative_prompt += u.prompt_tokens
            self.cumulative_completion += u.completion_tokens
            self.cumulative_cost += u.cost_usd()
        if self.state == "profile" and self._profile_ready():
            self._set_state("app_intake")
        return items

    # --- снимки ----------------------------------------------------------

    def memory_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            kb=self.kb.all(), working=self.working.all(),
            short_term=self.messages[1:], profile=self.profile.all())

    # --- ход диалога ----------------------------------------------------

    # --- запуск агента этапа + статус ---------------------------------------

    def _handled_sub(self, state: str) -> str:
        """Под-агент, который ведёт ход на этапе (детерминированно по под-индексу)."""
        if self.training:
            return state
        if state in sm.SUB_STAGES:
            return self.orchestrator.sub_agent(state, self._substep(state))
        return STAGE_AGENTS.get(state, [state])[0]

    def _bump_substep(self, state: str) -> None:
        if not self.training and state in sm.SUB_STAGES:
            n = len(STAGE_AGENTS[state])
            self._set_substep(state, min(self._substep(state) + 1, n - 1))

    def _run_stage(self, state: str, handled: str, user_msg: dict,
                   extra_system: str | None = None) -> str:
        """Один вызов агента (под)этапа: payload → ответ → инвариант-валидатор.
        Возвращает ТОЛЬКО видимый ответ — завершённость этапа судит ОТДЕЛЬНЫЙ
        оркестратор (см. Orchestrator.judge), а не самоотчёт агента и не правила.
        В историю НЕ пишет — это делает ask() один раз для финального ответа."""
        snap = self.memory_snapshot()
        if self.training:
            stage_content = self.system_prompt
        else:
            stage_content = stage_system_prompt(handled)
            owns = sm.STAGE_OWNS.get(state)
            if owns:
                stage_content += (f"\n\nТВОЙ ЭТАП ВЛАДЕЕТ: {owns}. Только это можно "
                                  "менять здесь; решения других этапов сам не трогай.")
            if extra_system:
                stage_content += "\n\n" + extra_system
        stage_msg = {"role": "system", "content": stage_content}
        payload = mem.build_payload(stage_msg, state, self.training, snap,
                                    user_msg, self.keep_last)
        payload_estimate = tok.estimate_messages_tokens(payload)
        if payload_estimate > self.max_context_tokens:
            raise tok.ContextOverflowError(payload_estimate, self.max_context_tokens, 0)

        result = self._client.chat(payload, model=self.model,
                                   temperature=self.temperature)
        reply = mem.strip_stage_tag(mem.strip_advance_marker(result.content))
        usage = tok.Usage.from_api(result.usage)
        self._turn_cost += usage.cost_usd()
        self.cumulative_prompt += usage.prompt_tokens
        self.cumulative_completion += usage.completion_tokens
        if self._turn_primary is None:
            self._turn_primary = {
                "usage": usage, "payload_estimate": payload_estimate,
                "sent": sum(1 for m in payload if m["role"] != "system")}

        # ⛔ инвариант-валидатор: рекомендация-нарушение → перегенерация
        ids, vusage = inv.check_reply(self._client, self.model, reply)
        if vusage:
            vu = tok.Usage.from_api(vusage)
            self._turn_cost += vu.cost_usd()
            self.cumulative_prompt += vu.prompt_tokens
            self.cumulative_completion += vu.completion_tokens
        if ids:
            self._turn_inv.extend(inv.titles(ids))
            r2 = self._client.chat(
                payload + [{"role": "system", "content": inv.correction_note(ids)}],
                model=self.model, temperature=self.temperature)
            reply = mem.strip_stage_tag(mem.strip_advance_marker(r2.content))
            u2 = tok.Usage.from_api(r2.usage)
            self._turn_cost += u2.cost_usd()
            self.cumulative_prompt += u2.prompt_tokens
            self.cumulative_completion += u2.completion_tokens
        return reply

    def _revalidate(self, state: str) -> str:
        """Авто-проигрывание: этап подтверждает/обновляет своё решение под изменённое
        более раннее. Завершённость не проверяем — при возврате решение остаётся в
        силе (его регенерирует финализатор); оркестратор тут не нужен."""
        prev = self._result_of(state)
        directive = (
            "РЕЖИМ РЕВАЛИДАЦИИ. Ранее на этом этапе было решено: "
            f"«{prev or '—'}». Изменилось более раннее решение (см. ДАННЫЕ ЗАДАЧИ и "
            "историю диалога). Кратко подтверди, что решение твоего этапа остаётся в "
            "силе под новые данные, ОБНОВИ детали при необходимости и остановись. НЕ "
            "задавай лишних вопросов и НЕ обсуждай другие этапы.")
        # ревалидацию ведёт ФИНАЛИЗАТОР этапа
        handled = (STAGE_AGENTS[state][-1] if state in sm.SUB_STAGES
                   else self._handled_sub(state))
        return self._run_stage(
            state, handled, {"role": "user", "content": "Сверь свой этап с изменениями."},
            extra_system=directive)

    def _replay_forward(self, return_stage: str | None) -> list[dict]:
        """После правки раннего решения авто-проигрываем промежуточные этапы вперёд
        до return_stage (за один ход): каждый подтверждает решение под новые данные."""
        replayed: list[dict] = []
        if not return_stage:
            self._clear_detour()
            return replayed
        for _ in range(len(sm.TASK_STATES)):
            if self.state == return_stage:
                break
            nxt = sm.next_state(self.state)
            if nxt == self.state:
                break
            ok, _r = sm.can_transition(self.state, nxt, self._flags())
            if not ok:
                break
            self._set_state(nxt)
            if self.state == return_stage:
                # вернулись к месту правки — проинструктируем заново и закроем детур
                reply = self._kickoff_stage(self.state)
                replayed.append({"stage": self.state, "reply": reply, "state": "resume"})
                self._clear_detour()
                return replayed
            reply = self._revalidate(self.state)
            replayed.append({"stage": self.state, "reply": reply, "state": "done"})
            self._open_forward_gate(self.state)   # решение этапа в силе → гейт открыт
        if self.state == return_stage:
            self._clear_detour()
        return replayed

    def _do_revisit(self, owner: str, text: str,
                    lead_reply: str) -> tuple[str, list[dict]]:
        """Возврат к этапу-владельцу для правки раннего решения + авто-проигрывание
        промежуточных этапов обратно к месту, где правка потребовалась."""
        return_stage = self.state
        self._reset_gates_from(owner)
        self._set_detour(return_stage)
        self._goto_back(owner)
        # захват изменения в память (для панелей/контекста ревалидации) — это НЕ
        # влияет на переходы, их решает оркестратор
        self.working.upsert(mem.route_rules(owner, text))
        directive = (
            "Пользователь МЕНЯЕТ решение этого этапа. Примени изменение, кратко "
            "подтверди НОВОЕ значение и остановись. НЕ обсуждай другие этапы.")
        reply_owner = self._run_stage(
            owner, self._handled_sub(owner), {"role": "user", "content": text},
            extra_system=directive)

        parts = [p for p in (
            lead_reply,
            f"↩ Возврат на этап «{sm.describe(owner)}» — меняю это решение.",
            reply_owner) if p]
        self._open_forward_gate(owner)            # правка принята → гейт владельца открыт
        replayed = self._replay_forward(self._detour_return())
        tail = [c["reply"] for c in replayed if c.get("reply")]
        if tail:
            parts.append(tail[-1])                # инструктаж этапа возврата — в ответ
        return "\n\n".join(parts), replayed

    # --- автопереключение этапа + инструктаж (день 15) -----------------------

    def _kickoff_stage(self, state: str, handled: str | None = None) -> str:
        """Старт нового этапа: агент САМ инструктирует, что делать дальше — без
        ожидания вопроса пользователя «а что теперь»."""
        if handled is None:
            handled = self._handled_sub(state)
        directive = (
            "Предыдущий этап завершён — мы ТОЛЬКО ЧТО перешли на ЭТОТ этап. Одной "
            "фразой отметь переход и СРАЗУ проинструктируй пользователя: что нужно "
            "сделать/ответить на этом этапе — задай первый короткий вопрос (для "
            "этапа-совета дай первый шаг). НЕ жди, пока пользователь спросит «что "
            "дальше».")
        return self._run_stage(
            state, handled,
            {"role": "user", "content": "(система: переход к следующему этапу — проинструктируй)"},
            extra_system=directive)

    def _advance_and_kickoff(self) -> list[dict]:
        """Этап завершён → оркестратор переключает на СЛЕДУЮЩИЙ (один шаг) и сразу
        даёт его агенту проинструктировать пользователя. Дальше ждём ввода."""
        if self.state == "done":
            return []
        nxt = sm.next_state(self.state)
        if nxt == self.state:
            return []
        ok, _r = sm.can_transition(self.state, nxt, self._flags())
        if not ok:
            return []
        self._set_state(nxt)
        return [{"stage": self.state, "reply": self._kickoff_stage(self.state)}]

    def ask(self, text: str) -> TurnResult:
        message_tokens = tok.estimate_tokens(text)
        prev_state = self.state
        new_user = {"role": "user", "content": text}
        # аккумуляторы хода (заполняются внутри _run_stage)
        self._turn_cost = 0.0
        self._turn_primary = None
        self._turn_inv = []

        # 1) агент ТЕКУЩЕГО (под)этапа ведёт ход (без самоотчёта о статусе)
        handled = self._handled_sub(self.state)
        reply = self._run_stage(self.state, handled, new_user)

        gate_block = ""
        auto_replayed: list[dict] = []
        advanced_chain: list[dict] = []
        agent_status = "working"

        # 2) ОТДЕЛЬНЫЙ АГЕНТ-ОРКЕСТРАТОР семантически решает, завершил ли (под)агент
        #    свою работу — БЕЗ ключевых слов, словарей и страховок (день 15).
        if not self.training:
            tail = f"Пользователь: {text}\nАгент ({handled}): {reply[:900]}"
            decision, ousage = self.orchestrator.judge(self.state, handled, tail)
            if ousage:
                u = tok.Usage.from_api(ousage)
                self._turn_cost += u.cost_usd()
                self.cumulative_prompt += u.prompt_tokens
                self.cumulative_completion += u.completion_tokens

            owner = decision["revisit_owner"]
            detour_ret = self._detour_return()
            if owner and sm.is_before(owner, self.state):
                # пользователь меняет решение более раннего этапа → возврат к владельцу
                agent_status = "revisit"
                reply, auto_replayed = self._do_revisit(owner, text, reply)
            elif decision["blocked"] and self.state == "security_review":
                # ревью НЕ пройдено → гейт закрыт, назад на доработку (ребро разрешено)
                agent_status = "blocked"
                self.set_gate("security_passed", False)
                self._set_state("implementation")
                kr = self._kickoff_stage(self.state)
                advanced_chain = [{"stage": self.state, "reply": kr}]
                if kr:
                    reply = reply + "\n\n" + kr
            elif decision["stage_done"]:
                # этап завершён по факту → открыть гейт и переключить дальше + инструктаж
                agent_status = "done"
                self._record_result(self.state, decision["summary"])
                self._open_forward_gate(self.state)
                if detour_ret:
                    auto_replayed = self._replay_forward(detour_ret)
                    tail2 = [c["reply"] for c in auto_replayed if c.get("reply")]
                    if tail2:
                        reply = reply + "\n\n" + tail2[-1]
                else:
                    advanced_chain = self._advance_and_kickoff()
                    add = "\n\n".join(c["reply"] for c in advanced_chain if c.get("reply"))
                    if add:
                        reply = reply + "\n\n" + add
            elif decision["sub_done"]:
                # под-агент завершил свою часть → эстафета следующему под-агенту команды
                agent_status = "sub_done"
                self._bump_substep(self.state)
            # иначе работа этапа продолжается — остаёмся на месте

        # 3) сохраняем реплику пользователя и ФИНАЛЬНЫЙ ответ (один раз)
        self.messages.append(new_user)
        self._store.append_message(self.session_id, self.active_branch_id, "user", text)
        self.messages.append({"role": "assistant", "content": reply})
        self._store.append_message(self.session_id, self.active_branch_id, "assistant", reply)

        # стоимость хода = все вызовы агентов + валидаторы; токены — основной вызов
        primary = self._turn_primary or {
            "usage": tok.Usage.from_api({}), "payload_estimate": 0, "sent": 0}
        pu = primary["usage"]
        cost = self._turn_cost
        self.cumulative_cost += cost

        # 5) роутинг в память (профиль всегда; домен — по этапу)
        rsnap = self.memory_snapshot()
        route = mem.route(self._client, self.model, self.state, self.training,
                          text, reply, rsnap.kb, rsnap.working)
        self.profile.upsert(route.profile, source="chat")
        self.kb.upsert(route.kb, source_session=self.session_id)
        self.working.upsert(route.working)
        route_tokens, route_cost = 0, 0.0
        if route.usage:
            u = tok.Usage.from_api(route.usage)
            route_cost = u.cost_usd()
            route_tokens = u.total_tokens
            self.cumulative_prompt += u.prompt_tokens
            self.cumulative_completion += u.completion_tokens
            self.cumulative_cost += route_cost

        transitioned = self.state != prev_state
        detour_now = self._detour_return() or ""
        after = self.memory_snapshot()
        return TurnResult(
            reply=reply, message_tokens=message_tokens,
            prompt_tokens=pu.prompt_tokens, completion_tokens=pu.completion_tokens,
            total_tokens=pu.total_tokens, cost_usd=cost,
            cumulative_prompt=self.cumulative_prompt,
            cumulative_completion=self.cumulative_completion,
            cumulative_cost=self.cumulative_cost,
            keep_last=self.keep_last, payload_estimate=primary["payload_estimate"],
            sent_messages=primary["sent"],
            state=self.state, prev_state=prev_state, transitioned=transitioned,
            step=sm.step_number(self.state), total_steps=sm.total_steps(),
            expected_action=sm.expected_action(self.state),
            stage_missing=self.stage_missing(), training=self.training,
            profile_count=len(after.profile), kb_count=len(after.kb),
            working_count=len(after.working),
            short_count=min(self.keep_last, len(after.short_term)),
            route=route.to_dict(), route_tokens=route_tokens, route_cost=route_cost,
            active_task_id=self.active_task_id,
            handled_by=handled, orchestrator_stage=self.state,
            orchestrator_tokens=0,
            gate_block=gate_block, flags=self._flags(),
            invariant_violations=self._turn_inv,
            agent_status=agent_status, detour_return=detour_now,
            auto_replayed=auto_replayed, advanced_chain=advanced_chain)

    @property
    def turn_count(self) -> int:
        return sum(1 for m in self.messages if m["role"] == "user")
