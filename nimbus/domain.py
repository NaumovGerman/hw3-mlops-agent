"""Private HTTP API. The only writer of tickets."""
import os

from fastapi import Depends, FastAPI, Header, HTTPException, Response

from .base import STATE, USERS, database, identity, uid
from .contracts import Account, Create, Service, Status, Ticket

app = FastAPI()
accounts = {a["tenant_id"]: a for a in STATE["accounts"]}
initial = {t["ticket_id"]: t for t in STATE["tickets"]}


def caller(x_service_key: str = Header(), x_space: str = Header(), user=Depends(identity)):
    if x_service_key != os.environ["SERVICE_KEY"]:
        raise HTTPException(403)
    return x_space, user, USERS[user]["tenant_id"]


@app.get("/ready")
async def ready():
    async with database() as db:
        await db.fetchval("SELECT 1 FROM tickets LIMIT 1")
    return {"ok": True}


@app.get("/account", response_model=Account)
async def account(ctx=Depends(caller)):
    return accounts[ctx[2]]


@app.get("/status/{service}", response_model=Status)
async def status(service: Service, ctx=Depends(caller)):
    region = accounts[ctx[2]]["region"]
    for s in STATE["service_statuses"]:
        if s["service_id"] == service and s["region"] == region:
            return s
    raise HTTPException(404)


@app.get("/tickets/{ticket}", response_model=Ticket)
async def get(ticket: str, ctx=Depends(caller)):
    space, owner, tenant = ctx
    body = initial.get(ticket)
    if body is None:
        async with database() as db:
            body = await db.fetchval("SELECT body FROM tickets WHERE space=$1 AND id=$2", space, ticket)
    if not body or body["tenant_id"] != tenant or body["user_id"] != owner:
        raise HTTPException(404)
    return body


@app.post("/tickets", response_model=Ticket)
async def create(data: Create, ctx=Depends(caller), x_lose_response: bool = Header(False)):
    space, owner, tenant = ctx
    draft = data.draft.model_dump()
    ticket = dict(draft, ticket_id="T" + uid()[:14].upper(), user_id=owner, tenant_id=tenant, status="open")
    async with database() as db:
        inserted = await db.fetchval("""
            INSERT INTO tickets VALUES ($1,$2,$3,$4,$5)
            ON CONFLICT (space,owner,proposal) DO NOTHING RETURNING body
        """, space, ticket["ticket_id"], owner, data.proposal_id, ticket)
        if not inserted:
            saved = await db.fetchval("""
                SELECT body FROM tickets WHERE space=$1 AND owner=$2 AND proposal=$3
            """, space, owner, data.proposal_id)
            if any(saved[k] != v for k, v in draft.items()):
                raise HTTPException(409)
            return saved
    if x_lose_response and space.startswith("test-"):
        # Deliberately incomplete HTTP body after COMMIT. Uvicorn closes the socket.
        return Response(b"", headers={"Content-Length": "1"})
    return inserted
