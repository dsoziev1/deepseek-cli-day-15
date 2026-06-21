#!/usr/bin/env python3
"""Слой 0 — персистентность (День 12): SQLite + память торт-эксперта + ПРОФИЛЬ.

Агент — эксперт-кондитер по тортам. День 12 добавляет ПЕРСОНАЛИЗАЦИЮ поверх
модели памяти. Данные хранятся РАЗДЕЛЬНО по scope:

  • краткосрочная (short-term)  — реплики диалога: `messages`; в запрос последние N;
  • рабочая (working)           — данные текущего торта (что печём, шаги, проблемы):
    `working_memory`, scope = сессия + задача;
  • база знаний (kb)            — общие знания о тортах (рецепты/техники/ингредиенты/
    проблемы/правила): `agent_knowledge`, scope = агент (AGENT_ID);
  • ПРОФИЛЬ пользователя (new!)  — предпочтения: уровень/стиль/формат/ограничения/
    регион: `user_profile`, scope = ПОЛЬЗОВАТЕЛЬ, подмешивается в КАЖДЫЙ запрос.

У сессии есть состояние (`state`): onboarding / training / baking / done
(см. statemachine.py).

Таблицы:
  users            — пользователь по имени;
  sessions         — чат: keep_last, активная ветка/задача, состояние (state);
  branches         — ветки чата (наследие day10);
  messages         — реплики (краткосрочная память);
  working_memory   — данные текущего торта (session_id + task_id);
  agent_knowledge  — общая база знаний о тортах (scope = агент);
  user_profile     — профиль/предпочтения пользователя (scope = user_id).
"""

from __future__ import annotations

import sqlite3
import threading
import uuid

# Один специализированный агент (Auth0-эксперт) — его база знаний общая.
AGENT_ID = "auth0"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sessions (
    id               TEXT PRIMARY KEY,
    user_id          INTEGER NOT NULL REFERENCES users(id),
    title            TEXT,
    created_at       TEXT NOT NULL DEFAULT (datetime('now')),
    strategy         TEXT    NOT NULL DEFAULT 'memory',
    keep_last        INTEGER NOT NULL DEFAULT 6,
    facts_json       TEXT    NOT NULL DEFAULT '{}',
    active_branch_id TEXT,
    active_task_id   TEXT,         -- текущая задача (рабочая память); = id сессии
    state            TEXT NOT NULL DEFAULT 'profile',  -- этап task state machine
    training_mode    INTEGER NOT NULL DEFAULT 0  -- режим обучения базы знаний (ортогонален этапу)
);

CREATE TABLE IF NOT EXISTS branches (
    id         TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    name       TEXT NOT NULL,
    parent_id  TEXT,                       -- ветка-родитель (NULL для main)
    fork_len   INTEGER NOT NULL DEFAULT 0, -- сколько реплик родителя унаследовано
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    branch_id  TEXT NOT NULL REFERENCES branches(id),
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- РАБОЧАЯ память: данные текущего торта. Scope = сессия + задача.
-- UNIQUE(slot) даёт upsert и автодедуп: один слот = одно актуальное значение.
CREATE TABLE IF NOT EXISTS working_memory (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    task_id    TEXT NOT NULL,
    kind       TEXT NOT NULL,   -- spec | step | issue | decision
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(session_id, task_id, kind, key)
);

-- БАЗА ЗНАНИЙ агента о тортах (долговременная память). Scope = агент (общая для
-- всех). Наполняется в режиме обучения. source_session — откуда пришло знание.
CREATE TABLE IF NOT EXISTS agent_knowledge (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    agent          TEXT NOT NULL,   -- AGENT_ID ('cake')
    kind           TEXT NOT NULL,   -- recipe | technique | ingredient | troubleshooting | rule
    key            TEXT NOT NULL,
    value          TEXT NOT NULL,
    source_session TEXT,
    updated_at     TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(agent, kind, key)
);

-- ПРОФИЛЬ пользователя (персонализация, день 12). Scope = пользователь,
-- подмешивается в КАЖДЫЙ запрос. source = как получено ('survey'|'history'|'chat').
CREATE TABLE IF NOT EXISTS user_profile (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id),
    kind       TEXT NOT NULL,   -- skill | style | format | constraint | region
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    source     TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(user_id, kind, key)
);

CREATE INDEX IF NOT EXISTS idx_messages_branch  ON messages(branch_id, id);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_branches_session ON branches(session_id, id);
CREATE INDEX IF NOT EXISTS idx_sessions_user    ON sessions(user_id, id);
CREATE INDEX IF NOT EXISTS idx_wm_task          ON working_memory(session_id, task_id);
CREATE INDEX IF NOT EXISTS idx_kb_agent         ON agent_knowledge(agent, kind);
CREATE INDEX IF NOT EXISTS idx_profile_user     ON user_profile(user_id, kind);
"""


class Store:
    """SQLite-хранилище: пользователи, чаты, ветки, сообщения."""

    def __init__(self, path: str = "day10.db") -> None:
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # --- пользователи ---------------------------------------------------

    def get_or_create_user(self, name: str) -> dict:
        name = name.strip()
        if not name:
            raise ValueError("Имя пользователя не может быть пустым.")
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO users(name) VALUES (?)", (name,))
            if cur.rowcount == 0:
                row = self._conn.execute(
                    "SELECT id, name FROM users WHERE name = ?", (name,)).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT id, name FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
            self._conn.commit()
            return {"id": row["id"], "name": row["name"]}

    def get_user(self, user_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name FROM users WHERE id = ?", (user_id,)).fetchone()
        return {"id": row["id"], "name": row["name"]} if row else None

    # --- сессии (чаты) --------------------------------------------------

    def create_session(self, user_id: int, title: str | None = None) -> str:
        """Создаёт чат и его главную ветку (main), возвращает id чата."""
        session_id = str(uuid.uuid4())
        branch_id = str(uuid.uuid4())
        with self._lock:
            # active_task_id = id сессии: одна сессия = одна задача по умолчанию;
            # «Новая задача» в UI меняет его и обнуляет рабочую память.
            self._conn.execute(
                "INSERT INTO sessions(id, user_id, title, active_branch_id, "
                "active_task_id) VALUES (?, ?, ?, ?, ?)",
                (session_id, user_id, title, branch_id, session_id))
            self._conn.execute(
                "INSERT INTO branches(id, session_id, name, parent_id, fork_len) "
                "VALUES (?, ?, 'main', NULL, 0)", (branch_id, session_id))
            self._conn.commit()
        return session_id

    def list_sessions(self, user_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.strategy,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id)
                           AS msg_count,
                       (SELECT COUNT(*) FROM branches b WHERE b.session_id = s.id)
                           AS branch_count,
                       (SELECT m.content FROM messages m
                          WHERE m.session_id = s.id AND m.role = 'user'
                          ORDER BY m.id LIMIT 1) AS first_user_msg
                FROM sessions s WHERE s.user_id = ?
                ORDER BY s.created_at DESC, s.rowid DESC
                """, (user_id,)).fetchall()
        return [dict(r) for r in rows]

    def session_owner(self, session_id: str) -> int | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return row["user_id"] if row else None

    def get_session_meta(self, session_id: str) -> dict | None:
        """keep_last, активная ветка/задача и СОСТОЯНИЕ машины состояний чата."""
        with self._lock:
            row = self._conn.execute(
                "SELECT strategy, keep_last, facts_json, active_branch_id, "
                "active_task_id, state, training_mode FROM sessions WHERE id = ?",
                (session_id,)).fetchone()
        return dict(row) if row else None

    def get_state(self, session_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT state FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return row["state"] if row else None

    def set_state(self, session_id: str, state: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET state = ? WHERE id = ?", (state, session_id))
            self._conn.commit()

    def set_training(self, session_id: str, on: bool) -> None:
        """Режим обучения базы знаний — ОРТОГОНАЛЕН этапу задачи (этап на паузе)."""
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET training_mode = ? WHERE id = ?",
                (1 if on else 0, session_id))
            self._conn.commit()

    def update_strategy(self, session_id: str, strategy: str, keep_last: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET strategy = ?, keep_last = ? WHERE id = ?",
                (strategy, keep_last, session_id))
            self._conn.commit()

    def update_facts(self, session_id: str, facts_json: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET facts_json = ? WHERE id = ?",
                (facts_json, session_id))
            self._conn.commit()

    def set_active_branch(self, session_id: str, branch_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET active_branch_id = ? WHERE id = ?",
                (branch_id, session_id))
            self._conn.commit()

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM branches WHERE session_id = ?", (session_id,))
            # рабочая память живёт на уровне сессии — удаляем вместе с ней;
            # долговременная (long_term_memory) — на уровне пользователя, НЕ трогаем.
            self._conn.execute(
                "DELETE FROM working_memory WHERE session_id = ?", (session_id,))
            cur = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # --- активная задача (граница рабочей памяти, день 11) --------------

    def get_active_task(self, session_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT active_task_id FROM sessions WHERE id = ?",
                (session_id,)).fetchone()
        return row["active_task_id"] if row else None

    def set_active_task(self, session_id: str, task_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET active_task_id = ? WHERE id = ?",
                (task_id, session_id))
            self._conn.commit()

    # --- рабочая память (working, день 11) ------------------------------

    def wm_all(self, session_id: str, task_id: str) -> list[dict]:
        """Все записи рабочей памяти текущей задачи."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, key, value, updated_at FROM working_memory "
                "WHERE session_id = ? AND task_id = ? ORDER BY kind, key",
                (session_id, task_id)).fetchall()
        return [dict(r) for r in rows]

    def wm_upsert(self, session_id: str, task_id: str,
                  kind: str, key: str, value: str) -> None:
        """Записать слот рабочей памяти (новое значение перезаписывает старое)."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO working_memory(session_id, task_id, kind, key, value) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(session_id, task_id, kind, key) "
                "DO UPDATE SET value = excluded.value, updated_at = datetime('now')",
                (session_id, task_id, kind, key, value))
            self._conn.commit()

    def wm_clear(self, session_id: str, task_id: str) -> None:
        """Очистить рабочую память задачи (граница новой задачи)."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM working_memory WHERE session_id = ? AND task_id = ?",
                (session_id, task_id))
            self._conn.commit()

    # --- профиль пользователя (персонализация, день 12) -----------------

    def profile_all(self, user_id: int) -> list[dict]:
        """Весь профиль пользователя (предпочтения; подмешивается в запрос)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, key, value, source, updated_at FROM user_profile "
                "WHERE user_id = ? ORDER BY kind, key", (user_id,)).fetchall()
        return [dict(r) for r in rows]

    def profile_upsert(self, user_id: int, kind: str, key: str, value: str,
                       source: str | None = None) -> None:
        """Записать слот профиля (upsert + автодедуп по слоту)."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO user_profile(user_id, kind, key, value, source) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(user_id, kind, key) "
                "DO UPDATE SET value = excluded.value, source = excluded.source, "
                "updated_at = datetime('now')",
                (user_id, kind, key, value, source))
            self._conn.commit()

    # --- база знаний агента (долговременная память, день 11) ------------

    def kb_all(self, agent: str = AGENT_ID) -> list[dict]:
        """Вся база знаний агента о тортах (общая для всех сессий)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, key, value, source_session, updated_at "
                "FROM agent_knowledge WHERE agent = ? ORDER BY kind, key",
                (agent,)).fetchall()
        return [dict(r) for r in rows]

    def kb_upsert(self, kind: str, key: str, value: str,
                  source_session: str | None = None, agent: str = AGENT_ID) -> None:
        """Записать знание в базу (upsert + автодедуп по слоту)."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO agent_knowledge"
                "(agent, kind, key, value, source_session) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(agent, kind, key) "
                "DO UPDATE SET value = excluded.value, "
                "source_session = excluded.source_session, "
                "updated_at = datetime('now')",
                (agent, kind, key, value, source_session))
            self._conn.commit()

    # --- ветки (branching, день 10) ------------------------------------

    def create_branch(self, session_id: str, name: str, parent_id: str,
                      fork_len: int) -> str:
        """Создаёт ветку от parent_id, унаследовав первые fork_len реплик."""
        branch_id = str(uuid.uuid4())
        with self._lock:
            self._conn.execute(
                "INSERT INTO branches(id, session_id, name, parent_id, fork_len) "
                "VALUES (?, ?, ?, ?, ?)",
                (branch_id, session_id, name, parent_id, fork_len))
            self._conn.commit()
        return branch_id

    def get_branch(self, branch_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, session_id, name, parent_id, fork_len, created_at "
                "FROM branches WHERE id = ?", (branch_id,)).fetchone()
        return dict(row) if row else None

    def list_branches(self, session_id: str) -> list[dict]:
        """Ветки чата с длиной (число реплik в полной истории ветки)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, parent_id, fork_len, created_at "
                "FROM branches WHERE session_id = ? ORDER BY created_at, rowid",
                (session_id,)).fetchall()
            out = []
            for r in rows:
                msgs = self._branch_messages_nolock(r["id"])
                d = dict(r)
                d["length"] = len(msgs)
                out.append(d)
        return out

    # --- сообщения ------------------------------------------------------

    def _branch_messages_nolock(self, branch_id: str) -> list[dict]:
        br = self._conn.execute(
            "SELECT parent_id, fork_len FROM branches WHERE id = ?",
            (branch_id,)).fetchone()
        if br is None:
            return []
        base = []
        if br["parent_id"]:
            base = self._branch_messages_nolock(br["parent_id"])[: br["fork_len"]]
        rows = self._conn.execute(
            "SELECT role, content FROM messages WHERE branch_id = ? ORDER BY id",
            (branch_id,)).fetchall()
        own = [{"role": r["role"], "content": r["content"]} for r in rows]
        return base + own

    def branch_messages(self, branch_id: str) -> list[dict]:
        """Полная история ветки = история родителя до точки ветвления + свои."""
        with self._lock:
            return self._branch_messages_nolock(branch_id)

    def active_branch_messages(self, session_id: str) -> list[dict]:
        """История активной ветки чата (для восстановления на экране)."""
        meta = self.get_session_meta(session_id)
        if not meta or not meta.get("active_branch_id"):
            return []
        return self.branch_messages(meta["active_branch_id"])

    def append_message(self, session_id: str, branch_id: str,
                      role: str, content: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages(session_id, branch_id, role, content) "
                "VALUES (?, ?, ?, ?)", (session_id, branch_id, role, content))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
