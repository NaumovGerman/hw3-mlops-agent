import json
import os
import time
import tomllib
from contextlib import asynccontextmanager, contextmanager
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import asyncpg
from fastapi import Header, HTTPException

CFG = tomllib.loads(Path("config.toml").read_text())
LLM = os.environ["LLM_URL"].rstrip("/")
EMBEDDING = os.environ["EMBEDDING_URL"].rstrip("/")
DOMAIN = "http://domain:8000"
STATE = json.loads(Path("data/service_state.json").read_text())
USERS = {u["user_id"]: u for u in STATE["identities"]}
TOKENS = {u: os.environ[u.upper()] for u in USERS}
assert len(set(TOKENS.values())) == len(USERS) and all(TOKENS.values())


def digest(data):
    return sha256(data).hexdigest()[:16]


def revision(*paths):
    return digest(b"".join(p.read_bytes() for p in sorted(paths)))


CODE = revision(*Path("nimbus").glob("*.py"), Path("nimbus/schema.sql"), Path("requirements.txt"))
CONFIG_ID = revision(Path("config.toml"))
CORPUS = revision(Path("data/knowledge.jsonl"))


def uid():
    return uuid4().hex


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def redact(text):
    for key in [*TOKENS.values(), *(os.environ[k] for k in ("SERVICE_KEY", "DB_PASSWORD"))]:
        text = text.replace(key, "[redacted]")
    return text


def headers(user):
    return {"Authorization": f"Bearer {TOKENS[user]}"}


def identity(authorization: str = Header("")):
    for user in USERS:
        if authorization == headers(user)["Authorization"]:
            return user
    raise HTTPException(401, "Неверный токен")


@asynccontextmanager
async def database():
    conn = await asyncpg.connect(host="db", database="nimbus", user="postgres",
                                 password=os.environ["DB_PASSWORD"], timeout=4, command_timeout=8)
    try:
        await conn.set_type_codec("jsonb", encoder=dump, decoder=json.loads, schema="pg_catalog")
        yield conn
    finally:
        await conn.close()


class Trace:
    def __init__(self, config, request_id=None):
        self.start = time.monotonic()
        self.id = request_id or uid()
        self.config = config
        self.events = []
        self.ttft = None

    def ms(self):
        return round((time.monotonic() - self.start) * 1000, 2)

    @contextmanager
    def span(self, name, **details):
        event = dict(name=name, start=self.ms(), status="ok", **details)
        self.events.append(event)
        try:
            yield event
        except BaseException as e:
            event.update(status="error", error=type(e).__name__)
            raise
        finally:
            event["ms"] = round(self.ms() - event["start"], 2)

    def export(self, state):
        result = dict(id=self.id, config=self.config, code=CODE, settings=CONFIG_ID,
                      corpus=CORPUS, state=state, ttft=self.ttft, ms=self.ms(), spans=self.events)
        return json.loads(redact(dump(result)))
