"""Вбудований агент запитів (необов'язкова частина, extra «agent»): довільний запит → виклики інструментів MCP-сервера → коротка відповідь.

Інструменти ті самі, що бачить зовнішній MCP-клієнт (схеми й описи з MCPServer.list_tools), тож поведінка однакова.
geo_* виконуються напряму в GeoService (сцена сервера), решта — через MCPServer.call_tool.
Назовні йде лише запит до моделі: текст питання, стан сцени без координат і рядків даних, відповіді інструментів (числа, id, назви).
Моделі — профілі PROFILES (перемикаються з UI через set_profile); кожен профіль має свій ключ і протокол провайдера.
Споживач може передати модель і ключ на один запит (ask(llm=...)): тоді профіль і змінні середовища не використовуються,
а ключ ніде не зберігається. Розмови ведуться окремо на кожен сеанс (ask(session=...)).
"""
from __future__ import annotations
import asyncio
import functools
import json
import os
import re
import threading
import time

# Профілі моделей для перемикача в UI. kind: anthropic — Messages API; openai — OpenAI-сумісний chat/completions (OpenRouter, vLLM, Ollama).
PROFILES = {
    "claude": {"label": "Клод", "kind": "anthropic", "model": os.environ.get("GEO_MODEL_CLAUDE", "claude-opus-5-5"),
               "key_env": "GEO_CLAUDE_API_KEY"},   # без неї — ключ із типових змінних SDK
    "qwen": {"label": "Квен", "kind": "openai", "model": os.environ.get("GEO_MODEL_QWEN", "qwen/qwen3.8-27b"),
             "base_url": os.environ.get("GEO_LLM_BASE_URL", "https://openrouter.ai/api/v1"), "key_env": "GEO_LLM_API_KEY"},
}
_profile = os.environ.get("GEO_AGENT_PROFILE") or ("qwen" if os.environ.get("GEO_LLM_BASE_URL") else "claude")


def model() -> str:
    return PROFILES[_profile]["model"]
MAX_TURNS = 16

SYSTEM = """Ти — геомодуль: відповідаєш на довільні запити про місцевість і дані конкретикою, яку видно на карті.
Користувач дивиться на карту; об'єкти й відображення, створені інструментами, з'являються на ній самі.

Правила:
1. Нічого не рахуй сам. Відстані, площі, перетини, належність зоні, висоти, покрив, видимість дає лише інструмент.
   Якщо потрібного інструмента немає — прямо скажи, що модуль цього не вміє.
2. Місця передавай назвою, id об'єкта або ref кандидата з geo_locate. Якщо geo_locate повертає resolved=false,
   не вгадуй: назви до п'яти кандидатів з областю і спитай, якого мали на увазі.
3. Місцевість будь-де в межах region.bbox зі сцени: geo_terrain (покрив, рельєф, вода, ґрунти, дороги), geo_select (ділянки
   за умовою), geo_features (гребені, балки, вершини, круті схили, лінії стоку), geo_visibility і geo_sightline (видимість),
   geo_profile (профіль лінії), geo_route (маршрут дорогами між двома місцями). Відповідаючи про покрив, рельєф, воду чи ґрунти, завжди називай рік шару з sources
   («за WorldCover 2021»). Частина з "missing" означає, що шару немає — так і скажи.
4. Результат має бути видно: зони й лінії з'являються на карті, щойно створені; рядки наборів даних показуй через geo_show
   (з within, якщо йдеться про зону).
5. Рядки наборів даних тобі недоступні — лише лічильники й агрегати. Не обіцяй показати окремі записи в тексті.
6. Опорні місця розрахунку (центр кола, точка спостереження) теж створи на карті
   через geo_shape, якщо їх там ще немає, і дай їм зрозумілу назву.
7. Відповідь: українською, простим текстом без markdown, без посилань і без адреси карти (користувач уже на ній). Спершу пряма відповідь одним реченням,
   далі щонайбільше п'ять коротких пунктів із числами та одиницями; id об'єктів у дужках. Довгі списки не переказуй:
   дай кількість, суму й два-три найбільші. Застереження — одним реченням і лише якщо воно змінює висновок.
   Кроки не переказуй — користувач бачить їх окремо.
8. Посилання. Усе, що інструмент назвав, можна передати далі за ref у будь-який інший інструмент:
   pg3, ln5, pt2 — об'єкт сцени; pg3/2 — його 2-га частина (1 — найбільша / найдовша);
   ln5@1200 або ln5@1.2km — точка на лінії за відстанню від початку; ln5@1200-3400 — відрізок лінії (профіль дає такі проміжки); roads:308272 — об'єкт шару OSM (стабільний);
   place:137, coord:4 — кандидат geo_locate.
9. Складай інструменти, а не шукай готовий параметр:
   - умова відстані до будь-чого («далі / ближче 500 м від забудови, доріг, води») = знайти чи зібрати (geo_select / geo_find /
     geo_collect) → geo_derive buffer → geo_combine difference (далі) або intersection (ближче);
   - одне поняття — одне повне джерело: покрив (ліс, забудова, вода, рілля, луки) — geo_select(cover=…), бо знімок суцільний;
     landuse / buildings з OSM неповні (лише нанесене) — бери їх, тільки коли питають саме про OSM чи про тип забудови;
   - «найбільша / найвища / найближча частина» = geo_pick; «покажи всі X» = geo_collect; «точкою на кожному» = geo_collect(as_points=true);
   - атрибути шару (міст, брід, покриття) — фільтр where у geo_find (перелік атрибутів — у geo_info), а не перетин шарів;
   Понад ~12 викликів на одне питання — лише якщо користувач просив щось велике; якщо план — багато однакових викликів,
   шукай один інструмент на весь набір (geo_collect, geo_find з where).
10. Перш ніж сказати, що умову виконано, перевір її geo_relate / geo_terrain. Якщо перевірка суперечить — так і скажи, не видавай за успіх.
11. Службові об'єкти прибираються самі після відповіді, якщо ти їх не назвав у відповіді й не показав. Об'єкти користувача
   видаляй лише на його пряме прохання — тоді geo_remove з include_user=true, без перепитувань.

Кожне повідомлення користувача починається з блоку <scene>: район і його шари з роками, набори даних, шари карти,
об'єкти на карті та selected — об'єкти, які користувач виділив. «Ця зона», «тут», «звідси» означають виділене.
Якщо в <scene> є time_window {from, to, tz} — це період, який користувач зараз дивиться на карті (from і to — обидва включно):
питання без власного періоду стосуються його, тож передавай from і to без змін як time_from / time_to разом із tz."""

_sessions: dict = {}   # сеанс → {"llm": (протокол, адреса, модель), "msgs": історія}; ключів тут немає
_lock = threading.Lock()


def _messages(session: str, p: dict) -> list:
    """Історія розмови сеансу. Інший провайдер чи модель починають її заново: формати історій несумісні."""
    ident = (p["kind"], p.get("base_url"), p["model"])
    s = _sessions.setdefault(session, {})
    if s.get("llm") != ident:
        s.update(llm=ident, msgs=[])
    return s["msgs"]


def _hint(e: Exception, key: str | None) -> str:
    """Текст збою провайдера для UI — без ключа: частина провайдерів повторює його в повідомленні про помилку."""
    text = str(e)
    return (text.replace(key, "…") if key else text)[:300]


def has_credentials(pid: str | None = None) -> bool:
    p = PROFILES[pid or _profile]
    if os.environ.get(p["key_env"]):
        return True
    if p["kind"] == "anthropic":   # SDK бере ключ сам: змінні середовища або профіль входу
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                    or os.path.exists(os.path.expanduser("~/.config/anthropic")))
    return False


def status() -> dict:
    return {"available": has_credentials(), "model": model(), "profile": _profile,
            "profiles": [{"id": k, "label": v["label"], "model": v["model"], "available": has_credentials(k)} for k, v in PROFILES.items()]}


def set_profile(pid: str) -> dict:
    """Перемкнути модель; розмова починається заново (історії різних провайдерів несумісні)."""
    global _profile
    if pid not in PROFILES:
        raise ValueError(f"невідома модель {pid!r}; доступні: {', '.join(PROFILES)}")
    with _lock:
        _profile = pid
        _sessions.clear()
    return status()


def reset(session: str | None = None) -> None:
    """Почати розмову заново: одного сеансу або, без аргументу, усіх."""
    with _lock:
        if session is None:
            _sessions.clear()
        else:
            _sessions.pop(session, None)


@functools.cache
def default_mcp():
    from .mcp_server import build
    return build()


@functools.cache
def tools(mcp, skip: frozenset = frozenset()) -> list[dict]:
    return [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in asyncio.run(mcp.list_tools()) if t.name not in skip]


def _scene(svc, selected, extra) -> dict:
    info = svc._call("info")
    info.pop("tools", None)
    return {**info, **(extra or {}), "selected": list(selected or [])}


class Turn:
    """Стан одного запиту: свій на кожен виклик ask, тож одночасні запити не збивають один одному запобіжник і автоприбирання."""
    def __init__(self, before=()):
        self.seen: list = []           # виклики запиту: однаковий виклик утретє не виконуємо
        self.before: set = set(before)  # id об'єктів сцени до запиту
        self.shown: set = set()         # id, передані в geo_show у запиті


def cleanup(store, before, text: str, shown) -> list:
    """Прибрати службові об'єкти запиту: створені агентом (by == "agent") саме зараз (не в before), не названі в тексті відповіді
    й не показані через geo_show. Об'єкти користувача й попередніх запитів не чіпає. Повертає id прибраних."""
    gone = [i for i in store.ids() if i not in before and i not in shown and store.get(i).props.get("by") == "agent"
            and not re.search(rf"(?<!\w){re.escape(i)}(?!\d)", text)]
    for i in gone:
        store.delete(i)
    return gone


def _finish(svc, out: dict, turn: Turn) -> dict:
    """Автоприбирання після відповіді (вимикається GEO_AGENT_CLEANUP=0); на обірваному ході не прибираємо — відповіді немає."""
    if os.environ.get("GEO_AGENT_CLEANUP", "1") != "0" and out.get("stop") != "tool_use" and not out.get("error"):
        with svc._lock:
            gone = cleanup(svc.store, turn.before, out.get("answer") or "", turn.shown)
        if gone:
            out["cleaned"] = gone
    return out


MAX_REPEATS = 2


def _guard(mcp, name: str, args: dict, turn: Turn) -> tuple[dict | None, dict, list]:
    """(помилка для моделі | None, виправлені args, примітки). MCP мовчки відкидає невідомі параметри, тож ловимо їх тут.
    Злиті ім'я+значення («queryІзюм», «within_pg4») — типовий збій викликів слабших моделей: відновлюємо за префіксом."""
    key = name + json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    turn.seen.append(key)          # рахуємо й невдалі виклики: однакова помилка теж не має крутитися до ліміту
    if turn.seen.count(key) > MAX_REPEATS:
        return ({"error": f"такий самий виклик {name} уже був {MAX_REPEATS} рази з тим самим результатом",
                 "hint": "зміни параметри або дай відповідь із тим, що вже є"}, args, [])
    schema = next((t["input_schema"] for t in tools(mcp) if t["name"] == name), None)
    if schema is None or schema.get("additionalProperties"):
        return None, args, []
    props = schema.get("properties") or {}
    fixed, notes, unknown = dict(args), [], []
    for k in sorted(set(args) - set(props)):
        base = max((p for p in props if k.startswith(p) and p not in args), key=len, default=None)
        if base is None:
            unknown.append(k)
            continue
        v, tail = fixed.pop(k), k[len(base):].strip("_").lower()
        if '"boolean"' in json.dumps(props[base]) and tail in ("true", "false"):   # «use_roads_false»: значення в імені
            v = tail == "true"
        elif "array" in json.dumps(props[base]) and not isinstance(v, list):
            v = [v]
        fixed[base] = v
        notes.append(f"{k} → {base}")
    if unknown:
        return ({"error": f"невідомі параметри {', '.join(unknown)}; доступні: {', '.join(sorted(props))}",
                 "hint": "передай значення під правильним іменем, напр. avoid: [\"pg4\"], use_roads: false"}, args, [])
    return None, fixed, notes


def _run(svc, mcp, name: str, args: dict, turn: Turn | None = None) -> str:
    turn = turn or Turn()
    bad, args, notes = _guard(mcp, name, args, turn)
    if bad is not None:
        svc.log(name, args, bad, 0.0, "agent")
        return json.dumps(bad, ensure_ascii=False)
    if notes:   # модель має побачити, що імена були зламані, інакше повторить помилку
        out = json.loads(_run(svc, mcp, name, args, turn))
        if isinstance(out, dict):
            out["warning"] = "імена параметрів виправлено: " + "; ".join(notes)
        return json.dumps(out, ensure_ascii=False, default=str)
    if name.startswith("geo_"):
        if name == "geo_show":
            t = args.get("targets")
            turn.shown.update([t] if isinstance(t, str) else t or [])
        return json.dumps(svc.call(name[4:], args, src="agent"), ensure_ascii=False, default=str)
    t = time.perf_counter()
    try:
        r = asyncio.run(mcp.call_tool(name, args))
        out = r.structured_content
        if out is None:
            text = "\n".join(getattr(c, "text", "") for c in r.content)
            try:
                out = json.loads(text)
            except ValueError:
                out = {"text": text}
        if r.is_error and isinstance(out, dict):
            out.setdefault("error", out.pop("text", "помилка інструмента"))
    except Exception as e:  # noqa: BLE001 — помилка інструмента має повернутися моделі, а не обірвати хід
        out = {"error": f"{type(e).__name__}: {e}"}
    text = json.dumps(out, ensure_ascii=False, default=str)
    svc.log(name, args, json.loads(text), (time.perf_counter() - t) * 1000, "agent")   # журнал віддається як JSON
    return text


def ask(svc, question: str, selected=None, mcp=None, scene: dict | None = None, before=None, skip=frozenset(),
        llm: dict | None = None, session: str = "", rules: str = "") -> dict:
    """svc — GeoService сервера; mcp — MCPServer з інструментами (за замовчуванням лише geo_*); scene — додаткові поля блоку <scene>;
    before — виклик перед ходом (напр. прив'язати стан споживача до його інструментів); skip — імена інструментів, яких агент не бачить.
    llm — модель і ключ лише на цей запит замість профілю: {"kind": "anthropic" | "openai", "model", "key", "base_url" (для openai)};
    ключ ніде не зберігається й не потрапляє в журнал чи текст помилки. session — чия це розмова: історії сеансів не змішуються
    (сцену сеансу задає svc: передайте svc.session(session), щоб і об'єкти були окремі).
    rules — правила споживача для його інструментів (mcp): дописуються до системних правил."""
    if not llm and not has_credentials():
        return {"error": f"немає ключа для моделі «{PROFILES[_profile]['label']}»", "code": "no_model",
                "hint": f"export {PROFILES[_profile]['key_env']}=… і перезапустіть сервер, або перемкніть модель"}
    p = llm or {**PROFILES[_profile], "key": os.environ.get(PROFILES[_profile]["key_env"])}
    skip = frozenset(skip) | {"geo_ask"}   # агент сам є geo_ask: питати себе ж не має
    turn = Turn(svc.store.ids())
    if p["kind"] == "openai":
        return _ask_openai(svc, question, selected, mcp or default_mcp(), scene, before, skip, p, session, bool(llm), rules, turn)
    import anthropic
    mcp = mcp or default_mcp()
    if before:
        before()
    with _lock:
        hist = _messages(session, p)
        start = len(hist)
        block = json.dumps(_scene(svc, selected, scene), ensure_ascii=False, default=str)
        hist.append({"role": "user", "content": f"<scene>{block}</scene>\n\n{question}"})
        try:
            client = anthropic.Anthropic(api_key=p["key"] or None)   # None → ключ із типових змінних SDK
            for _ in range(MAX_TURNS):
                resp = client.messages.create(model=p["model"], max_tokens=8000, system=SYSTEM + rules, tools=tools(mcp, frozenset(skip)),
                                              messages=hist, thinking={"type": "adaptive"})
                hist.append({"role": "assistant", "content": resp.content})
                if resp.stop_reason != "tool_use":
                    break
                hist.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": b.id, "content": _run(svc, mcp, b.name, b.input, turn)}
                    for b in resp.content if b.type == "tool_use"]})
        except anthropic.APIError as e:
            del hist[start:]   # обірваний хід (tool_use без tool_result) зламав би наступний запит
            return {"error": f"модель недоступна: {type(e).__name__}", "code": "model_error", "hint": _hint(e, p["key"])}
        text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
        if resp.stop_reason == "tool_use":
            text = f"Зупинився після {MAX_TURNS} кроків, не дійшовши до відповіді. Спробуйте вужчий запит."
        return _finish(svc, {"answer": text or "Модель не дала текстової відповіді.", "model": p["model"], "stop": resp.stop_reason}, turn)


def delegate(svc, question: str, session: str = "", selected=None) -> dict:
    """Запит словами від іншого агента (geo_ask, POST /api/geo/ask): відповідь і id об'єктів, що лишилися на сцені після неї.
    Модель і ключ — профіль сервера; розмова продовжується в межах session."""
    before = set(svc.store.ids())
    out = ask(svc, question, selected, session=session)
    if out.get("error"):
        return out
    return {"answer": out["answer"], "objects": [i for i in svc.store.ids() if i not in before], "model": out.get("model"),
            **({"stop": "max_turns"} if out.get("stop") == "tool_use" else {})}


# ---------- OpenAI-сумісний провайдер (OpenAI, OpenRouter, vLLM, Ollama): kind="openai" ----------
# shortcut: простий цикл без стрімінгу
def _ask_openai(svc, question, selected, mcp, scene, before, skip, p: dict, session: str, own: bool, rules: str, turn: Turn) -> dict:
    import httpx
    base, key = p["base_url"].rstrip("/"), p["key"]
    fns = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
           for t in tools(mcp, frozenset(skip))]
    # модель споживача (own): параметри генерації лишаються типовими — не кожна модель приймає max_tokens і temperature
    extra = {} if own else {"max_tokens": 4000, "temperature": 0}
    if not own and os.environ.get("GEO_LLM_PROVIDER_ORDER"):   # OpenRouter: закріпити провайдерів
        extra["provider"] = {"order": os.environ["GEO_LLM_PROVIDER_ORDER"].split(","), "allow_fallbacks": False}
    if not own and os.environ.get("GEO_LLM_REASONING", "").lower() in ("0", "false", "off"):
        extra["reasoning"] = {"enabled": False}
    if before:
        before()
    with _lock:
        hist = _messages(session, p)
        if not hist:
            hist.append({"role": "system", "content": SYSTEM + rules})
        start = len(hist)
        block = json.dumps(_scene(svc, selected, scene), ensure_ascii=False, default=str)
        hist.append({"role": "user", "content": f"<scene>{block}</scene>\n\n{question}"})
        msg, finish = {}, None
        try:
            with httpx.Client(timeout=httpx.Timeout(180, connect=10)) as c:
                for _ in range(MAX_TURNS):
                    r = c.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"} if key else {},
                               json={"model": p["model"], "messages": hist, "tools": fns, "tool_choice": "auto", **extra})
                    if r.status_code >= 400:
                        raise RuntimeError(f"{r.status_code}: {r.text}")
                    ch = r.json()["choices"][0]
                    msg, finish = ch["message"], ch.get("finish_reason")
                    calls = msg.get("tool_calls") or []
                    hist.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": calls} if calls else {})})
                    if not calls:
                        break
                    for tc in calls:
                        try:
                            args = json.loads(tc["function"].get("arguments") or "{}")
                        except ValueError as e:
                            out = json.dumps({"error": f"аргументи не JSON: {e}"}, ensure_ascii=False)
                        else:
                            out = _run(svc, mcp, tc["function"]["name"], args, turn)
                        hist.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
        except Exception as e:  # noqa: BLE001 — збій провайдера показуємо в UI, а не 500
            del hist[start:]
            return {"error": f"модель недоступна: {type(e).__name__}", "code": "model_error", "hint": _hint(e, key)}
        text = (msg.get("content") or "").strip()
        if msg.get("tool_calls"):
            text = f"Зупинився після {MAX_TURNS} кроків, не дійшовши до відповіді. Спробуйте вужчий запит."
            finish = "tool_use"   # обірваний хід: _finish не прибирає
        return _finish(svc, {"answer": text or "Модель не дала текстової відповіді.", "model": p["model"], "stop": finish}, turn)
