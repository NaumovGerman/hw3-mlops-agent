import asyncio
import logging
import os
from contextlib import asynccontextmanager

import anyio
import asyncpg
import httpx
from fastapi import Depends, FastAPI, HTTPException, Path
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from . import agent, store
from .base import CFG, DOMAIN, EMBEDDING, LLM, Trace, database, dump, identity, redact, uid
from .contracts import Confirmation, Fact, Message

CONFIG = os.getenv("CONFIG", "baseline")
assert CONFIG in {"baseline", "candidate"}
SPACE = os.getenv("TEST_SPACE", "live")
CORPUS = os.getenv("TEST_CORPUS", "main")
slots = asyncio.Semaphore(CFG["max_parallel"])


@asynccontextmanager
async def lifespan(app):
    # A single server process owns each space. Recover abandoned requests on restart.
    async with database() as db:
        await db.execute("UPDATE requests SET state='cancelled' WHERE space=$1 AND state='running'", SPACE)
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/ready")
async def ready():
    async with database() as db:
        await db.fetchval("SELECT '[1]'::vector")
        count = await db.fetchval("SELECT count(*) FROM chunks WHERE corpus=$1", CORPUS)
    return {"config": CONFIG, "chunks": count}


@app.get("/health")
async def health():
    result = await ready()
    async with httpx.AsyncClient(timeout=4) as client:
        result["domain"] = (await client.get(DOMAIN + "/ready")).raise_for_status().json()["ok"]
        for key, url in (("model", LLM), ("embedding", EMBEDDING)):
            try:
                models = (await client.get(url + "/models")).raise_for_status().json()["data"]
                result[key] = next((m["id"] for m in models if m["id"] == CFG[key]), "unavailable")
            except httpx.HTTPError:
                result[key] = "unavailable"
    return result


@app.put("/memory/{name}")
async def write(fact: Fact, name: str = Path(pattern=r"^[\w-]{1,60}$"), owner=Depends(identity)):
    async with database() as db:
        return await store.remember(db, SPACE, owner, name, redact(fact.value))


@app.get("/memory/{name}")
async def recall(name: str, owner=Depends(identity)):
    async with database() as db:
        fact = await db.fetchrow("""
            SELECT name, value, version FROM memories
            WHERE space=$1 AND owner=$2 AND name=$3 AND NOT deleted
        """, SPACE, owner, name)
    if not fact:
        raise HTTPException(404)
    return dict(fact)


@app.delete("/memory/{name}")
async def delete(name: str = Path(pattern=r"^[\w-]{1,60}$"), owner=Depends(identity)):
    async with database() as db:
        return await store.remember(db, SPACE, owner, name, None)


@app.get("/requests/{request_id}")
async def request_state(request_id: str, owner=Depends(identity)):
    async with database() as db:
        row = await db.fetchrow("""
            SELECT id,state,config,answer,proposal FROM requests WHERE space=$1 AND owner=$2 AND id=$3
        """, SPACE, owner, request_id)
    if not row:
        raise HTTPException(404)
    return dict(row)


def event(kind, value):
    return f"event: {kind}\ndata: {dump(value)}\n\n"


async def replay(row):
    yield event("start", {"id": row["id"], "config": row["config"], "replay": True})
    if row["answer"]:
        yield event("text", row["answer"])
    if row["proposal"]:
        yield event("proposal", row["proposal"])
    yield event("end", row["state"])


async def finish(trace, owner, session, state, answer, proposal):
    async with database() as db, db.transaction():
        if state == "done" and proposal:
            await db.execute("""
                UPDATE proposals SET valid=false WHERE space=$1 AND owner=$2 AND session=$3 AND valid
            """, SPACE, owner, session)
            await db.execute("""
                INSERT INTO proposals (id,space,owner,session,draft) VALUES ($1,$2,$3,$4,$5)
            """, proposal["id"], SPACE, owner, session, proposal["draft"])
        with trace.span("persist"):
            await db.execute("""
                UPDATE requests SET state=$2, answer=$3, proposal=$4 WHERE id=$1
            """, trace.id, state, answer if state == "done" else None, proposal if state == "done" else None)
        await db.execute("UPDATE requests SET trace=$2 WHERE id=$1", trace.id, trace.export(state))


async def stream(trace, owner, message):
    state, answer, proposal, reason = "cancelled", "", None, ""
    try:
        yield event("start", {"id": trace.id, "config": CONFIG})
        async with asyncio.timeout(CFG["deadline"]), slots, database() as db, httpx.AsyncClient() as client:
            with trace.span("stream") as span:
                async for kind, value in agent.run(db, client, trace, SPACE, owner, message, CORPUS):
                    if kind == "proposal":
                        proposal = {"id": uid(), "draft": value}
                        continue
                    if kind == "text":
                        if value.strip() and trace.ttft is None:
                            trace.ttft = trace.ms()
                        answer += value
                    yield event(kind, value)
                span["answer"] = answer
        state = "done"
    except (agent.Limit, TimeoutError) as e:
        state, reason = "limit", str(e) or "Общий срок запроса истёк"
    except (ValidationError, ValueError):
        state, reason = "error", "Некорректная команда или ответ инструмента"
    except Exception as exc:
        logging.warning("request %s: %s", trace.id, type(exc).__name__)
        state, reason = "error", "Не удалось получить данные. Попробуйте позже."
    finally:
        with anyio.CancelScope(shield=True):
            await finish(trace, owner, message.session, state, answer, proposal)
    if reason:
        yield event("error", reason)
    if proposal and state == "done":
        yield event("proposal", proposal)
    yield event("end", state)


@app.post("/chat")
async def chat(message: Message, owner=Depends(identity)):
    trace = Trace(CONFIG)
    message.text = redact(message.text)
    async with database() as db:
        try:
            await db.execute("""
                INSERT INTO requests (id,space,owner,session,idem,question,state,config)
                VALUES ($1,$2,$3,$4,$5,$6,'running',$7)
            """, trace.id, SPACE, owner, message.session, message.idempotency_key, message.text, CONFIG)
        except asyncpg.UniqueViolationError:
            row = await db.fetchrow("SELECT * FROM requests WHERE space=$1 AND owner=$2 AND idem=$3",
                                    SPACE, owner, message.idempotency_key)
            if not row or row["state"] == "running" or (row["question"], row["session"]) != (message.text, message.session):
                raise HTTPException(409, "Диалог занят или ключ уже использован")
            return StreamingResponse(replay(row), media_type="text/event-stream")
    return StreamingResponse(stream(trace, owner, message), media_type="text/event-stream")


@app.post("/confirm")
async def confirm(data: Confirmation, owner=Depends(identity)):
    trace = Trace(CONFIG)
    async with database() as db, db.transaction():
        row = await db.fetchrow("""
            SELECT * FROM proposals WHERE space=$1 AND owner=$2 AND id=$3 FOR UPDATE
        """, SPACE, owner, data.proposal_id)
        if not row:
            raise HTTPException(404)
        if not row["valid"] or (row["idem"] and row["idem"] != data.idempotency_key):
            raise HTTPException(409, "Предложение устарело или ключ изменён")
        if row["ticket"]:
            return row["ticket"]
        try:
            await db.execute("UPDATE proposals SET idem=$2 WHERE id=$1", row["id"], data.idempotency_key)
        except asyncpg.UniqueViolationError:
            raise HTTPException(409, "Ключ связан с другим предложением")
        args = {"proposal_id": row["id"], "draft": row["draft"]}
        try:
            async with asyncio.timeout(CFG["deadline"]), slots, httpx.AsyncClient() as client:
                ticket = await agent.remote(client, trace, SPACE, owner, "create_ticket", args,
                                            lose=os.getenv("TEST_LOSS") == "1")
        except (httpx.HTTPError, TimeoutError, ValidationError):
            raise HTTPException(503, "Результат неизвестен. Повторите подтверждение с тем же ключом.")
        await db.execute("UPDATE proposals SET ticket=$2 WHERE id=$1", row["id"], ticket)
        await db.execute("""
            INSERT INTO requests (id,space,owner,session,state,config,trace)
            VALUES ($1,$2,$3,$4,'confirmed',$5,$6)
        """, trace.id, SPACE, owner, row["session"], CONFIG, trace.export("confirmed"))
        return ticket
