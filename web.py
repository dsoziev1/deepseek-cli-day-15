#!/usr/bin/env python3
"""Слой 3 — веб (FastAPI): Auth0-ассистент с task state machine (День 13).

В UI видны:
  • СТЕППЕР ЭТАПОВ (profile → app_intake → provisioning → setup → testing →
    support → done) с подсветкой текущего, «ожидаемым действием» и «чего не хватает»;
  • кнопки «← Назад» (−1) и «Далее →» (+1, без перескоков);
  • 🔵 ПРОФИЛЬ, 🟣 БАЗА ЗНАНИЙ, 🟡 ДАННЫЕ ЗАДАЧИ;
  • режим обучения (наполнение базы знаний; задача на паузе).

Этап сохраняется в БД — после перезапуска сервера диалог продолжается с того же
места. Запуск:  uvicorn web:app --reload  →  http://127.0.0.1:8000
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

import invariants as inv
import statemachine as sm
import tokens as tok
from agent import Agent
from llm_client import LLMClient, LLMError
from store import Store

load_dotenv()

app = FastAPI(title="Auth0 task-state-machine assistant — День 13")

_llm_client: LLMClient | None = None
_store: Store | None = None
_agents: dict[str, Agent] = {}


class LoginRequest(BaseModel):
    name: str


class NewSessionRequest(BaseModel):
    user_id: int


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.on_event("startup")
def _startup() -> None:
    global _llm_client, _store
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    db_path = os.environ.get("DEEPSEEK_DB", "day15.db")
    _llm_client = LLMClient(api_key)
    _store = Store(db_path)
    app.state.model = model
    print(f"[startup] Auth0 task-FSM; модель: {model}; БД: {db_path}", flush=True)


def _get_agent(session_id: str) -> Agent:
    agent = _agents.get(session_id)
    if agent is not None:
        return agent
    owner_id = _store.session_owner(session_id)
    if owner_id is None:
        raise KeyError(session_id)
    user = _store.get_user(owner_id)
    agent = Agent(_llm_client, _store, session_id,
                  user_name=user["name"] if user else None,
                  model=app.state.model)
    _agents[session_id] = agent
    print(f"[restore] чат {session_id} (этап={agent.state}, "
          f"обучение={agent.training})", flush=True)
    return agent


def _state_payload(agent: Agent) -> dict:
    snap = agent.memory_snapshot()
    short = snap.short_term[-agent.keep_last:] if agent.keep_last > 0 else []
    return {
        "stages": list(sm.TASK_STATES),
        "state": agent.state,
        "step": sm.step_number(agent.state),
        "total": sm.total_steps(),
        "state_desc": sm.describe(agent.state),
        "expected": sm.expected_action(agent.state),
        "stage_missing": agent.stage_missing(),
        "training": agent.training,
        "flags": agent._flags(),
        "gates": {f"{a}->{b}": g for (a, b), g in sm.GATES.items()},
        "profile_required": list(sm.REQUIRED_PROFILE),
        "profile": [i.to_dict() for i in snap.profile],
        "kb": [i.to_dict() for i in snap.kb],
        "working": [i.to_dict() for i in snap.working],
        "short_term": short,
        "counts": {"profile": len(snap.profile), "kb": len(snap.kb),
                   "working": len(snap.working)},
    }


@app.post("/login")
async def login(req: LoginRequest):
    name = req.name.strip()
    if not name:
        return JSONResponse(status_code=400, content={"error": "Введите имя."})
    user = _store.get_or_create_user(name)
    return {"user": user, "sessions": _store.list_sessions(user["id"])}


@app.post("/session")
async def new_session(req: NewSessionRequest):
    if _store.get_user(req.user_id) is None:
        return JSONResponse(status_code=404, content={"error": "Пользователь не найден."})
    return {"session_id": _store.create_session(req.user_id)}


@app.get("/session/{session_id}/messages")
async def get_messages(session_id: str):
    if _store.session_owner(session_id) is None:
        return JSONResponse(status_code=404, content={"error": "Чат не найден."})
    return {"session_id": session_id,
            "messages": _store.active_branch_messages(session_id)}


@app.get("/invariants")
async def get_invariants():
    return {"invariants": [
        {"id": i.id, "title": i.title, "rule": i.rule, "bypass": i.bypass_example}
        for i in inv.INVARIANTS]}


@app.get("/session/{session_id}/state")
async def get_state(session_id: str):
    try:
        agent = _get_agent(session_id)
    except KeyError:
        return JSONResponse(status_code=404, content={"error": "Чат не найден."})
    return _state_payload(agent)


def _act(session_id: str, fn):
    try:
        agent = _get_agent(session_id)
    except KeyError:
        return JSONResponse(status_code=404, content={"error": "Чат не найден."})
    fn(agent)
    return _state_payload(agent)


@app.post("/session/{session_id}/back")
async def go_back(session_id: str):
    return _act(session_id, lambda a: a.back())


@app.post("/session/{session_id}/advance")
async def go_advance(session_id: str):
    return _act(session_id, lambda a: a.advance())


@app.post("/session/{session_id}/training/{on}")
async def set_training(session_id: str, on: str):
    return _act(session_id, lambda a: a.set_training(on == "on"))


@app.post("/session/{session_id}/task/new")
async def new_task(session_id: str):
    return _act(session_id, lambda a: a.new_task())


@app.post("/session/{session_id}/profile/infer")
async def profile_infer(session_id: str):
    try:
        agent = _get_agent(session_id)
    except KeyError:
        return JSONResponse(status_code=404, content={"error": "Чат не найден."})
    try:
        items = await run_in_threadpool(agent.infer_profile_from_history)
    except LLMError as e:
        return JSONResponse(status_code=502, content={"error": str(e)})
    return {"inferred": [i.to_dict() for i in items], **_state_payload(agent)}


@app.post("/chat")
async def chat(req: ChatRequest):
    message = req.message.strip()
    if not message:
        return JSONResponse(status_code=400, content={"error": "Пустое сообщение."})
    try:
        agent = _get_agent(req.session_id)
    except KeyError:
        return JSONResponse(status_code=404, content={"error": "Чат не найден."})
    try:
        t = await run_in_threadpool(agent.ask, message)
    except tok.ContextOverflowError as e:
        return JSONResponse(status_code=413, content={"error": str(e), "overflow": True})
    except LLMError as e:
        return JSONResponse(status_code=502, content={"error": str(e)})

    tr = f" → {t.state}" if t.transitioned else ""
    print(f"[chat] {req.session_id} #{agent.turn_count} [{t.prev_state}{tr}] "
          f"шаг {t.step}/{t.total_steps}{' (обучение)' if t.training else ''} "
          f"${t.cumulative_cost:.6f}", flush=True)
    return {
        "session_id": req.session_id, "reply": t.reply,
        "cost": {"turn_usd": t.cost_usd, "cumulative_usd": t.cumulative_cost,
                 "cumulative_prompt": t.cumulative_prompt},
        "task": {"state": t.state, "prev": t.prev_state, "transitioned": t.transitioned,
                 "step": t.step, "total": t.total_steps, "desc": sm.describe(t.state),
                 "expected": t.expected_action, "stage_missing": t.stage_missing,
                 "training": t.training},
        "memory": {"counts": {"profile": t.profile_count, "kb": t.kb_count,
                              "working": t.working_count},
                   "route": t.route, "route_tokens": t.route_tokens},
        # мультиагент: что решил оркестратор и какой агент ответил
        "agents": {"orchestrator_stage": t.orchestrator_stage,
                   "handled_by": t.handled_by,
                   "orchestrator_tokens": t.orchestrator_tokens},
        # день 15: контролируемые переходы (отказ в переходе) + инварианты
        "gate_block": t.gate_block,
        "invariants": {"violations": t.invariant_violations},
        # день 15: статус агента, возврат к раннему этапу и авто-проигрывание
        "status": t.agent_status,
        "detour_return": t.detour_return,
        "auto_replayed": t.auto_replayed,
        "advanced_chain": t.advanced_chain,
        # полный снимок состояния — чтобы фронт обновил степпер прямо из ответа
        "view": _state_payload(agent),
    }


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    _agents.pop(session_id, None)
    return {"deleted": _store.delete_session(session_id), "session_id": session_id}


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    # no-store: после перезапуска сервера браузер не покажет старую версию JS
    return HTMLResponse(content=PAGE, headers={"Cache-Control": "no-store"})


PAGE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Контролируемые переходы + агенты — День 15</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 940px; margin: 22px auto;
         padding: 0 16px; background: #0d1117; color: #e6edf3; }
  h1 { font-size: 1.2rem; } h3 { font-size: .82rem; margin: 0 0 4px; }
  .hint { color: #8b949e; font-size: .82rem; }
  .card { border: 1px solid #30363d; border-radius: 8px; padding: 14px;
          background: #161b22; margin: 12px 0; }
  #log { min-height: 180px; }
  .msg { margin: 8px 0; padding: 8px 12px; border-radius: 8px; white-space: pre-wrap;
         word-wrap: break-word; line-height: 1.45; }
  .user { background: #1f3050; } .bot { background: #1c2430; }
  .err { background: #3a1f1f; color: #ff9b9b; } .sys { background: #2a2410; color: #e8d99b; }
  .role { font-size: .72rem; color: #8b949e; display: block; margin-bottom: 2px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  input { padding: 8px; font-size: .95rem; border-radius: 8px;
          border: 1px solid #30363d; background: #0d1117; color: #e6edf3; }
  #msg, #name { flex: 1; }
  button { padding: 9px 15px; font-size: .9rem; border: 0; border-radius: 8px;
           background: #2f81f7; color: #fff; cursor: pointer; }
  button:disabled { opacity: .45; cursor: default; }
  button.sec { background: #30363d; }
  .sess { display: flex; justify-content: space-between; align-items: center;
          gap: 8px; padding: 8px 10px; border: 1px solid #30363d; border-radius: 8px;
          margin: 6px 0; cursor: pointer; background: #11151c; }
  .sess:hover { border-color: #2f81f7; }
  .hidden { display: none; }
  /* степпер */
  .stepper { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
  .stp { font-size: .72rem; padding: 4px 9px; border-radius: 99px; border: 1px solid #30363d;
         color: #8b949e; background: #11151c; }
  .stp.done { color: #7ee787; border-color: #2c5a35; }
  .stp.cur { color: #fff; border-color: #2f81f7; background: #1f3050; font-weight: 600; }
  .arrow { color: #475061; }
  .expected { font-size: .8rem; color: #d7b36b; margin-top: 8px; }
  .miss { font-size: .76rem; color: #ff9b9b; margin-top: 4px; }
  .navrow { margin-top: 10px; }
  /* память */
  .mem { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }
  .layer { border: 1px solid #30363d; border-radius: 8px; padding: 8px 10px; background: #11151c; }
  .layer.prof { border-top: 3px solid #5aa9e6; }
  .layer.kb { border-top: 3px solid #b07cff; }
  .layer.work { border-top: 3px solid #e0c04f; }
  .item { font-size: .76rem; margin: 3px 0; line-height: 1.35; }
  .item .k { color: #c9d1d9; }
  .kind { font-size: .64rem; background: #21304a; padding: 1px 5px; border-radius: 6px; color: #cfe0ff; }
  .empty { font-size: .74rem; color: #56606b; }
  .tokmeta { font-size: .72rem; color: #8b949e; margin: -2px 0 8px 4px; }
  details { font-size: .76rem; margin: 6px 0; }
  details pre { white-space: pre-wrap; background: #11151c; padding: 8px; border-radius: 6px;
        font-size: .72rem; max-height: 200px; overflow: auto; }
  .via-rule { color: #7ee787; } .via-llm { color: #79c0ff; } .via-history { color: #e3a857; }
  @media (max-width: 720px){ .mem { grid-template-columns: 1fr; } }
</style>
</head>
<body>
  <h1>🔐 День 15 — Контролируемые переходы + команда агентов (IGA/SSO/тесты/NIST)</h1>
  <p class="hint">Жизненный цикл с <b>гейтами</b>: нельзя перепрыгнуть этап, а
    ключевые переходы заблокированы, пока не выполнено условие 🔒 — модель доступа
    выбрана (IGA), <b>план утверждён</b> → реализация, <b>NIST PASS</b> → финал.
    За этапы/под-роли отвечают отдельные агенты (IGA: интервьюер/аналитик/архитектор;
    реализация: SSO+IGA; тесты по аспектам; ревью по NIST), оркестратор раздаёт ход.
    Сверху — инварианты безопасности (блок «⛔ Инварианты»). Этап и гейты в БД →
    корректное продолжение после паузы.</p>

  <div id="loginCard" class="card">
    <div class="row"><input id="name" placeholder="Ваше имя…" autocomplete="off">
      <button onclick="login()">Войти</button></div>
  </div>

  <div id="sessionsCard" class="card hidden">
    <p>Привет, <b id="who"></b>!</p>
    <div id="sessions"></div>
    <div class="row" style="margin-top:10px">
      <button onclick="newChat()">+ Новый чат</button>
      <button class="sec" onclick="logout()">Сменить пользователя</button>
    </div>
  </div>

  <div id="chatCard" class="card hidden">
    <div class="card">
      <div class="stepper" id="stepper"></div>
      <div class="expected" id="expected"></div>
      <div class="miss" id="miss"></div>
      <div class="row navrow">
        <button class="sec" id="btnBack" onclick="goBack()">← Назад</button>
        <button class="sec" id="btnNext" onclick="goNext()">Далее →</button>
        <button class="sec" id="btnTrain" onclick="toggleTrain()">🎓 Обучение</button>
        <button class="sec" onclick="inferProfile()">🔎 Профиль из истории</button>
        <button class="sec" onclick="newTask()">🔌 Новое подключение</button>
      </div>
    </div>

    <div class="card"><div class="mem">
      <div class="layer prof"><h3>🔵 Профиль</h3><div id="prof"></div></div>
      <div class="layer kb"><h3>🟣 База знаний Auth0</h3><div id="memKb"></div></div>
      <div class="layer work"><h3>🟡 Данные задачи</h3><div id="memWork"></div></div>
    </div>
      <div id="gates" class="hint" style="margin-top:8px"></div>
    </div>

    <div class="card">
      <details><summary><b>⛔ Инварианты</b> (жёсткие правила безопасности) <span id="invCount" class="hint"></span></summary>
        <div id="invList"></div></details>
    </div>

    <div id="log" class="card"></div>
    <div class="row">
      <input id="msg" placeholder="Сообщение… Enter — отправить" autocomplete="off">
      <button id="send" onclick="send()">Отправить</button>
      <button class="sec" onclick="backToList()">← К чатам</button>
    </div>
  </div>

<script>
let user=null, sessionId=null, sessions=[], cur=null;
const LS_USER='day13_user', LS_SESSION='day13_session';
const SINGLE={skill:'роль/уровень', style:'стиль', format:'формат', region:'регион/язык'};
const $=id=>document.getElementById(id);
function show(id,on){ $(id).classList.toggle('hidden', !on); }
function esc(s){ return (s ?? '').toString().replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function usd(x){ return '$'+Number(x).toFixed(6); }
function add(role,text,cls){ const d=document.createElement('div'); d.className='msg '+cls;
  d.innerHTML='<span class="role">'+esc(role)+'</span>'+esc(text); $('log').appendChild(d); $('log').scrollTop=$('log').scrollHeight; }

async function login(){
  const name=$('name').value.trim(); if(!name) return;
  const r=await fetch('/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})});
  const d=await r.json(); if(!r.ok){ alert(d.error||'Ошибка'); return; }
  user=d.user; localStorage.setItem(LS_USER,user.name); $('who').textContent=user.name;
  show('loginCard',false); show('chatCard',false); show('sessionsCard',true);
  sessions=d.sessions||[]; renderSessions(sessions);
}
function renderSessions(list){
  const box=$('sessions'); box.innerHTML='';
  if(!list.length){ box.innerHTML='<p class="hint">Пока нет чатов.</p>'; return; }
  for(const s of list){ const div=document.createElement('div'); div.className='sess';
    const p=s.first_user_msg?esc(s.first_user_msg.slice(0,55)):'(пустой чат)';
    div.innerHTML='<span>'+p+'</span><span class="hint">'+s.msg_count+' сообщ.</span>';
    div.onclick=()=>openChat(s.id); box.appendChild(div); }
}
async function refreshSessions(){
  const r=await fetch('/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:user.name})});
  const d=await r.json(); sessions=d.sessions||[]; renderSessions(sessions);
}
async function newChat(){
  const r=await fetch('/session',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({user_id:user.id})});
  const d=await r.json(); if(!r.ok){ alert(d.error); return; } openChat(d.session_id);
}
async function loadInvariants(){
  const r=await fetch('/invariants',{cache:'no-store'}); if(!r.ok) return;
  const d=await r.json(); const list=d.invariants||[];
  $('invCount').textContent='('+list.length+')';
  $('invList').innerHTML=list.map(i=>'<div class="item">⛔ <b>'+esc(i.title)+'</b> <span class="kind">'+esc(i.id)+'</span>'
    +'<div class="hint">'+esc(i.rule)+'</div></div>').join('');
}
async function openChat(sid){
  sessionId=sid; localStorage.setItem(LS_SESSION,sid); $('log').innerHTML='';
  show('sessionsCard',false); show('chatCard',true);
  await loadInvariants();
  await loadState();
  const r=await fetch('/session/'+sid+'/messages'); const d=await r.json();
  for(const m of (d.messages||[])) add(m.role==='user'?'вы':'агент', m.content, m.role==='user'?'user':'bot');
  startPolling();           // держим степпер в актуальном состоянии
  $('msg').focus();
}

function renderStepper(c){
  const box=$('stepper'); box.innerHTML='';
  const ci=c.stages.indexOf(c.state);
  const flags=c.flags||{}, gates=c.gates||{};
  c.stages.forEach((s,i)=>{
    const sp=document.createElement('span');
    sp.className='stp '+(i<ci?'done':(i===ci?'cur':''));
    sp.textContent=(i+1)+'. '+s; box.appendChild(sp);
    if(i<c.stages.length-1){
      const a=document.createElement('span'); a.className='arrow';
      // замок на ребре, если переход гейтован и условие не выполнено
      const g=gates[s+'->'+c.stages[i+1]];
      a.textContent=(g && !flags[g])?'🔒':'›'; if(g) a.title='гейт: '+g;
      box.appendChild(a);
    }
  });
  // сводка гейтов
  const gl=Object.entries(gates).map(([e,g])=>(flags[g]?'✅':'🔒')+' '+g).join('  ');
  $('gates').textContent='гейты: '+gl;
  $('expected').textContent='шаг '+c.step+'/'+c.total+' · '+c.state_desc+(c.training?' · 🎓 ОБУЧЕНИЕ (задача на паузе)':'')+
    '\nОжидаемое действие: '+c.expected;
  $('miss').textContent = (c.stage_missing&&c.stage_missing.length)? ('не хватает для перехода: '+c.stage_missing.join(', ')) : '';
  $('btnBack').disabled = ci<=0;
  $('btnNext').disabled = c.state==='done';
  $('btnTrain').textContent = c.training?'✅ Завершить обучение':'🎓 Обучение';
}
function renderProfile(c){
  const single={}, constraints=[]; let region=null;
  (c.profile||[]).forEach(i=>{ if(i.kind==='constraint') constraints.push(i.value);
    else if(i.kind==='region') region=i.value; else single[i.kind]=i; });
  let h='';
  ['skill','style','format'].forEach(k=>{ const it=single[k];
    h+='<div class="item"><span class="k">'+SINGLE[k]+'</span>: '+(it?esc(it.value)+' <span class="via-'+(it.via||'llm')+'">['+(it.via||'?')+']</span>':'—')+'</div>'; });
  h+='<div class="item"><span class="k">регион/язык</span>: '+(region?esc(region):'—')+'</div>';
  h+='<div class="item"><span class="k">ограничения</span>: '+(constraints.length?constraints.map(esc).join(', '):'—')+'</div>';
  $('prof').innerHTML=h;
}
function renderItems(box,items){
  box.innerHTML=items.length?items.map(i=>'<div class="item"><span class="kind">'+esc(i.kind)+'</span> <span class="k">'+esc(i.key)+'</span>: '+esc(i.value)+'</div>').join('')
    :'<div class="empty">— пусто —</div>';
}
function renderState(c){
  if(!c || !c.stages){ console.warn('renderState: пустой ответ', c); return; }
  cur=c;
  try{ renderStepper(c); }catch(e){ console.error('renderStepper', e); }
  try{ renderProfile(c); }catch(e){ console.error('renderProfile', e); }
  try{ renderItems($('memKb'),c.kb||[]); renderItems($('memWork'),c.working||[]); }catch(e){ console.error('renderItems', e); }
}
async function loadState(){
  if(!sessionId) return;
  try{
    const r=await fetch('/session/'+sessionId+'/state',{cache:'no-store'});
    if(r.ok) renderState(await r.json());
    else console.warn('/state HTTP', r.status);
  }catch(e){ console.error('loadState', e); }
}
async function post(url){
  const r=await fetch(url,{method:'POST',cache:'no-store'}); const d=await r.json();
  if(r.ok) renderState(d); else console.warn('POST', url, r.status, d);
  return d;
}
// Автоопрос состояния — ГАРАНТИЯ, что степпер следует за бэкендом, даже если
// какой-то обработчик не обновил его. Лёгкий запрос (без LLM).
let pollTimer=null;
function startPolling(){ stopPolling(); pollTimer=setInterval(loadState, 2000); }
function stopPolling(){ if(pollTimer){ clearInterval(pollTimer); pollTimer=null; } }
async function goBack(){ await post('/session/'+sessionId+'/back'); add('система','⬅ Возврат на предыдущий этап: '+cur.state,'sys'); }
async function goNext(){ const before=cur.state; const d=await post('/session/'+sessionId+'/advance');
  add('система', d.state!==before?('➡ Переход вперёд: '+d.state):'Нельзя перейти: этап ещё не завершён ('+(d.stage_missing||[]).join(', ')+')','sys'); }
async function toggleTrain(){ await post('/session/'+sessionId+'/training/'+(cur.training?'off':'on'));
  add('система', cur.training?'🎓 Режим обучения: передавайте знания об Auth0 (задача на паузе).':'Обучение завершено — продолжаем задачу.','sys'); }
async function newTask(){ if(!confirm('Новое подключение? Данные задачи очистятся (профиль и база знаний сохранятся).')) return;
  await post('/session/'+sessionId+'/task/new'); add('система','Новое подключение — этап сброшен к началу.','sys'); }
async function inferProfile(){ const d=await post('/session/'+sessionId+'/profile/infer'); const n=(d.inferred||[]).length;
  add('система', n?('Из истории извлечено: '+d.inferred.map(i=>i.kind+'='+i.value).join(', ')):'Из истории профиль извлечь не удалось.','sys'); }

function routeBlock(route){
  const items=[...(route.profile||[]).map(i=>['🔵',i]),...(route.kb||[]).map(i=>['🟣',i]),...(route.working||[]).map(i=>['🟡',i])];
  const head=items.length?('в память: '+items.length+' запис.'):'в память ничего не добавлено';
  let inner=items.map(([ic,i])=>ic+' <span class="kind">'+esc(i.kind)+'</span> '+esc(i.key||'')+': '+esc(i.value)+
    ' <span class="via-'+(i.via||'llm')+'">['+(i.via||'llm')+']</span>').join('<br>')||'(ничего)';
  if(route.raw) inner+='<br><br><pre>'+esc(JSON.stringify(route.raw,null,2))+'</pre>';
  return '<details><summary>🧭 роутинг хода — '+head+'</summary>'+inner+'</details>';
}
function addMeta(d){
  const m=d.memory, t=d.task, ag=d.agents||{};
  const ivv=(d.invariants&&d.invariants.violations)||[];
  if(ivv.length) add('система','⛔ Сработал инвариант: ответ нарушал «'+ivv.join('», «')+'» — переписан.','sys');
  if(d.gate_block) add('система','🔒 Переход заблокирован: '+d.gate_block,'sys');
  // мультиагент: показываем выбор оркестратора и какой агент ответил
  add('система','🧭 оркестратор → агент «'+(ag.handled_by||t.state)+'» (статус: '+(d.status||'—')+')','sys');
  // день 15: оркестратор сам переключил этап вперёд и проинструктировал
  if(d.advanced_chain&&d.advanced_chain.length){
    add('система','▶ оркестратор переключил дальше: '+d.advanced_chain.map(x=>x.stage).join(' → ')+' (инструктаж в ответе)','sys');
  }
  // день 15: возврат к раннему этапу + авто-проигрывание промежуточных этапов
  if(d.auto_replayed&&d.auto_replayed.length){
    add('система','🔁 авто-проигрывание после правки: '+d.auto_replayed.map(x=>x.stage+'['+x.state+']').join(' → '),'sys');
  }
  if(d.detour_return) add('система','↩ активен возврат: после правки вернёмся на «'+d.detour_return+'»','sys');
  if(t.transitioned) add('система','⚙ Этап '+t.prev+' → '+t.state+' (шаг '+t.step+'/'+t.total+')','sys');
  const el=document.createElement('div'); el.className='tokmeta';
  let html='ответил агент «'+(ag.handled_by||t.state)+'» ('+t.step+'/'+t.total+') · память 🔵'+m.counts.profile+' 🟣'+m.counts.kb+' 🟡'+m.counts.working;
  if(m.route_tokens) html+=' · роутер +'+m.route_tokens+' ток.';
  html+='<br>стоимость хода '+usd(d.cost.turn_usd)+' · накопительно '+usd(d.cost.cumulative_usd);
  el.innerHTML=html; $('log').appendChild(el);
  const rb=document.createElement('div'); rb.innerHTML=routeBlock(m.route); $('log').appendChild(rb);
  $('log').scrollTop=$('log').scrollHeight;
}
async function send(){
  const text=$('msg').value.trim(); if(!text) return;
  add('вы',text,'user'); $('msg').value=''; $('send').disabled=true;
  try{
    const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_id:sessionId,message:text})});
    const d=await r.json();
    if(!r.ok){ add(d.overflow?'переполнение':'ошибка', d.error||('HTTP '+r.status),'err'); return; }
    add('агент',d.reply,'bot');
    // степпер — СРАЗУ из ответа (независимо от addMeta), затем подстрахуемся опросом
    if(d.view) renderState(d.view);
    try{ addMeta(d); }catch(e){ console.error('addMeta', e); }
    loadState();
  }catch(e){ add('ошибка','Сеть: '+e,'err'); } finally{ $('send').disabled=false; $('msg').focus(); }
}

function backToList(){ stopPolling(); localStorage.removeItem(LS_SESSION); show('chatCard',false); show('sessionsCard',true); refreshSessions(); }
function logout(){ stopPolling(); user=null; sessionId=null; sessions=[]; localStorage.removeItem(LS_USER); localStorage.removeItem(LS_SESSION);
  show('sessionsCard',false); show('chatCard',false); show('loginCard',true); $('name').focus(); }
async function autoLogin(){
  const name=localStorage.getItem(LS_USER); if(!name){ $('name').focus(); return; }
  $('name').value=name; await login();
  const last=localStorage.getItem(LS_SESSION); if(last && sessions.some(s=>s.id===last)) openChat(last);
}
$('name').addEventListener('keydown',e=>{ if(e.key==='Enter') login(); });
$('msg').addEventListener('keydown',e=>{ if(e.key==='Enter') send(); });
autoLogin();
</script>
</body>
</html>
"""
