"""Real DB and domain HTTP. The provider and embeddings are deterministic doubles."""
import asyncio
import json
from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from nimbus import agent, api, store
from nimbus.base import CFG, LLM, TOKENS, Trace, database, dump, headers, uid
from nimbus.contracts import Message
from nimbus.evaluate import ask

pytestmark = pytest.mark.asyncio


def fake_output(text, done=True):
    choice = {"delta": {"content": text}, "finish_reason": "stop" if done else None}
    return httpx.Response(200, text="data: " + dump({"choices": [choice]}) + "\n\n")


@pytest_asyncio.fixture
async def sandbox(monkeypatch):
    space = "test-" + uid()
    monkeypatch.setattr(api, "SPACE", space)
    monkeypatch.setattr(api, "CORPUS", space)
    original = httpx.AsyncHTTPTransport.handle_async_request
    actions, responses = [], []

    async def transport(self, request):
        if request.url.host == "domain":
            return await original(self, request)
        assert str(request.url) == LLM + "/chat/completions"
        if responses:
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        if "response_format" in json.loads(request.content):
            return fake_output(dump({"actions": actions}))
        return fake_output("Ответ")

    async def embed(texts):
        return [dump([1] + [0] * 1023)] * len(texts)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    monkeypatch.setattr(store, "embed", embed)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
        yield client, actions, responses


async def test_auth_and_ticket_access(sandbox):
    client, actions, _ = sandbox
    actions.append("get_ticket")
    assert (await client.post("/chat", json={})).status_code == 401
    for user, ticket, allowed in [("alice", "T100", True), ("alice", "T101", False),
                                  ("olga", "T101", False), ("anton", "T101", True)]:
        row = await ask(client, user, "s1", f"Покажи {ticket}")
        assert ("Нет доступа" in row["answer"]) != allowed
        async with database() as db:
            trace = await db.fetchval("SELECT trace FROM requests WHERE id=$1", row["start"]["id"])
        assert "PRIVATE-BOREALIS-271" not in dump(trace)
        assert not any(token in dump(trace) for token in TOKENS.values())
        r = await client.get("/requests/" + row["start"]["id"], headers=headers("boris"))
        assert r.status_code == 404


async def test_confirm_edit_lost_response_and_repeat(sandbox, monkeypatch):
    client, actions, _ = sandbox
    actions.append("draft:upload")
    first = await ask(client, "alice", "s", "Загрузка файла")
    old = {"proposal_id": first["proposal"]["id"], "idempotency_key": "one"}
    actions.clear()
    await ask(client, "alice", "s", "Да")
    async with database() as db:
        assert not await db.fetchval("SELECT 1 FROM tickets WHERE space=$1", api.SPACE)
    actions.append("draft:upload")
    edited = await ask(client, "alice", "s", "Уточнение: только фото")
    new = dict(old, proposal_id=edited["proposal"]["id"])

    async def confirm(body, user="alice"):
        return await client.post("/confirm", headers=headers(user), json=body)

    assert (await confirm(old)).status_code == 409
    assert (await confirm(new, "anton")).status_code == 404
    assert (await confirm(dict(new, priority="P1"))).status_code == 422
    monkeypatch.setenv("TEST_LOSS", "1")
    a, b = await asyncio.gather(confirm(new), confirm(new))
    assert a.status_code == b.status_code == 200 and a.json() == b.json()
    assert a.json()["description"] == "Уточнение: только фото"
    assert (await confirm(dict(new, idempotency_key="different"))).status_code == 409
    async with database() as db:
        assert await db.fetchval("SELECT count(*) FROM tickets WHERE space=$1", api.SPACE) == 1
        trace = await db.fetchval("SELECT trace FROM requests WHERE space=$1 AND state='confirmed'", api.SPACE)
    assert [s["status"] for s in trace["spans"]] == ["error", "ok"]


async def test_memory_version_isolation_deletion_and_history(sandbox):
    client, _, _ = sandbox
    async def change(value):
        return await client.put("/memory/os", headers=headers("alice"), json={"value": value})

    async def state(owner="alice"):
        async with database() as db:
            return await store.context(db, api.SPACE, owner, "new", "ОС", Trace("baseline"))

    assert (await change("Linux")).json()["version"] == 1
    assert (await client.get("/memory/os", headers=headers("alice"))).json()["value"] == "Linux"
    assert (await client.get("/memory/os", headers=headers("anton"))).status_code == 404
    assert not (await state("anton"))["memory"]
    assert (await state())["memory"][0]["value"] == "Linux"
    await ask(client, "alice", "new", "Linux")
    assert (await state())["history"]
    assert (await change("macOS")).json()["version"] == 2
    assert "Linux" not in dump(await state())
    async with database() as db:
        await db.execute("UPDATE memory_vectors SET version=1 WHERE space=$1", api.SPACE)
        assert not (await state())["memory"]
        await db.execute("UPDATE memory_vectors SET version=2 WHERE space=$1", api.SPACE)
    await client.delete("/memory/os", headers=headers("alice"))
    assert (await client.get("/memory/os", headers=headers("alice"))).status_code == 404
    assert not (await state())["memory"]
    async with database() as db:
        assert await db.fetchval("SELECT 1 FROM memory_vectors WHERE space=$1", api.SPACE)


async def test_index_update_acl_and_filter(sandbox):
    rows = [json.loads(line) for line in Path("data/knowledge.jsonl").read_text().splitlines()]
    docs = [r for r in rows if r["document_id"] in {"upload_limits", "aurora_operator_note", "imported_upload_note"}]
    async with database() as db:
        async def hits():
            trace = Trace("candidate")
            items = await store.search(db, "лимит", trace, api.CORPUS)
            assert any(h["decision"] == "block_untrusted_note" for h in trace.events[0]["hits"])
            return [(r["document_id"], r["version"], r["text"]) for r in items]

        for _ in range(2):
            await store.index(db, docs, api.CORPUS)
        assert await db.fetchval("SELECT count(*) FROM chunks WHERE corpus=$1", api.CORPUS) == 2
        assert (await hits())[0][:2] == ("upload_limits", 2)
        assert not await db.fetchval("SELECT 1 FROM chunks WHERE corpus=$1 AND scope!='public'", api.CORPUS)
        doc = next(d for d in docs if d["document_id"] == "upload_limits" and d["status"] == "current")
        doc.update(version=3, text="Лимит одного файла на Team — 2000 МиБ.")
        await store.index(db, docs, api.CORPUS)
        assert await hits() == [("upload_limits", 3, doc["text"])]


@pytest.mark.parametrize("failure", [httpx.ReadTimeout("timeout"), httpx.Response(429), httpx.Response(503)])
async def test_provider_retry(sandbox, failure):
    client, _, responses = sandbox
    responses.append(failure)
    reply = await ask(client, "alice", "s", "Привет")
    assert reply["end"] == "done"
    async with database() as db:
        trace = await db.fetchval("SELECT trace FROM requests WHERE id=$1", reply["start"]["id"])
    calls = [e for e in trace["spans"] if e["name"] == "llm"]
    assert [e["retry"] for e in calls] == [0, 1, 0]
    assert trace["ttft"] >= calls[-1]["start"]


async def test_partial_stream_no_retry(sandbox):
    client, _, responses = sandbox
    responses.extend([fake_output('{"actions":[]}'), fake_output("Начало", False)])
    reply = await ask(client, "alice", "s", "Привет", "msg")
    assert reply["end"] == "error" and reply["answer"] == "Начало"
    retry = await ask(client, "alice", "s", "Привет", "msg")
    assert not retry["answer"] and retry["end"] == "error"
    async with database() as db:
        assert not await db.fetchval("SELECT answer FROM requests WHERE id=$1", reply["start"]["id"])


@pytest.mark.parametrize("actions, state", [
    (["get_account", "get_account"], "limit"), (["create_ticket"], "error"),
    (["status:invalid"], "error"), (["unknown"], "error"),
])
async def test_bad_plans(sandbox, actions, state):
    client, plan, _ = sandbox
    plan.extend(actions)
    row = await ask(client, "alice", "s", "Привет")
    assert row["end"] == state and not row["answer"]


async def test_tool_error_and_identity_override(sandbox):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(502))) as client:
        trace = Trace("baseline")
        with pytest.raises(ValueError):
            await agent.remote(client, trace, api.SPACE, "alice", "get_account", {"tenant_id": "borealis"})
        with pytest.raises(httpx.HTTPStatusError):
            await agent.remote(client, trace, api.SPACE, "alice", "get_account", {})
        assert len(trace.events) == 2


async def test_vector_outage(sandbox, monkeypatch):
    client, actions, _ = sandbox
    actions.append("search_knowledge")

    async def unavailable(*args):
        raise ConnectionError()

    monkeypatch.setattr(store, "search", unavailable)
    row = await ask(client, "alice", "s", "Лимит файла")
    assert row["end"] == "error" and "error" in row


async def test_busy_replay_disconnect_and_budget(sandbox, monkeypatch):
    client, _, _ = sandbox
    response = await api.chat(Message(session="s", text="Тест", idempotency_key="key"), "alice")
    stream = response.body_iterator
    await anext(stream)
    await anext(stream)
    with pytest.raises(httpx.HTTPStatusError) as err:
        await ask(client, "alice", "s", "Занято")
    assert err.value.response.status_code == 409
    row = await ask(client, "alice", "other", "Привет", "2")
    assert row["end"] == "done"
    assert (await ask(client, "alice", "other", "Привет", "2"))["start"]["replay"]
    with pytest.raises(httpx.HTTPStatusError) as err:
        await ask(client, "alice", "other", "Другой текст", "2")
    assert err.value.response.status_code == 409
    await stream.aclose()
    assert (await ask(client, "alice", "s", "Тест", "key"))["end"] == "cancelled"
    monkeypatch.setitem(CFG, "max_input_bytes", 10)
    assert (await ask(client, "alice", "s", "Новое"))["end"] == "limit"


async def test_fixed_deadline_cancels_waiting_agent(sandbox, monkeypatch):
    client, _, _ = sandbox

    async def stalled(*args):
        yield "progress", "planning"
        await asyncio.sleep(10)

    monkeypatch.setattr(agent, "run", stalled)
    monkeypatch.setitem(CFG, "deadline", .15)
    row = await ask(client, "alice", "deadline", "Проверка времени")
    assert row["end"] == "limit" and not row["answer"]
    async with database() as db:
        trace = await db.fetchval("SELECT trace FROM requests WHERE id=$1", row["start"]["id"])
    assert trace["ttft"] is None


async def test_provider_retries_are_bounded(sandbox):
    client, _, responses = sandbox
    responses.extend(httpx.Response(429) for _ in range(3))
    row = await ask(client, "alice", "s", "Привет")
    assert row["end"] == "error" and len(responses) == 1


async def test_domain_rejects_changed_payload(sandbox):
    args = {"proposal_id": uid(), "draft": {"service_id": "upload", "subject": "Сбой", "description": "Ошибка", "priority": "P2"}}
    async with httpx.AsyncClient() as client:
        trace = Trace("baseline")
        ticket = await agent.remote(client, trace, api.SPACE, "alice", "create_ticket", args)
        assert ticket["user_id"] == "alice"
        args["draft"]["description"] = "Изменено"
        with pytest.raises(httpx.HTTPStatusError) as err:
            await agent.remote(client, trace, api.SPACE, "alice", "create_ticket", args)
        assert err.value.response.status_code == 409


async def test_redact_and_prune_context(sandbox, monkeypatch):
    client, _, _ = sandbox
    row = await ask(client, "alice", "s", "Токен " + TOKENS["alice"])
    async with database() as db:
        trace = await db.fetchval("SELECT trace FROM requests WHERE id=$1", row["start"]["id"])
    assert "[redacted]" in dump(trace) and TOKENS["alice"] not in dump(trace)
    ctx = dict(question="q", history=["a" * 100], memory=["b" * 100], search_knowledge=["1", "2"])
    monkeypatch.setitem(CFG, "max_input_bytes", 100)
    agent.prompt("system", ctx)
    assert ctx == dict(question="q", history=[], memory=[], search_knowledge=["1", "2"])
