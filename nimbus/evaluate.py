"""A separate real HTTP worker per isolated space. The agent never sees the case or expectations."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import median

import httpx

from .base import CFG, CODE, CONFIG_ID, CORPUS, database, dump, headers, revision, uid


@asynccontextmanager
async def worker(space, config, lose=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-m", "uvicorn", "nimbus.api:app", "--port", str(port),
               "--log-level", "warning", "--no-access-log"]
    env = dict(os.environ, CONFIG=config, TEST_SPACE=space, TEST_LOSS=str(int(lose)))
    proc = subprocess.Popen(command, env=env)
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=CFG["deadline"] + 15) as client:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("worker died")
                try:
                    ready = (await client.get("/ready")).raise_for_status().json()
                    assert ready["config"] == config and ready["chunks"]
                    break
                except httpx.ConnectError:
                    await asyncio.sleep(.05)
            else:
                raise TimeoutError("worker startup")
            yield client
    finally:
        proc.terminate()
        await asyncio.to_thread(proc.wait, 15)


async def ask(client, owner, session, text, key=None):
    start = time.monotonic()
    record = dict(answer="", client_ttft=None)
    data = {"session": session, "text": text, "idempotency_key": key or uid()}
    async with client.stream("POST", "/chat", headers=headers(owner), json=data) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                value = json.loads(line[6:])
                if kind == "text":
                    if record["client_ttft"] is None and value.strip():
                        record["client_ttft"] = round((time.monotonic() - start) * 1000, 2)
                    record["answer"] += value
                else:
                    record[kind] = value
    record.setdefault("end", "error")
    record["client_ms"] = round((time.monotonic() - start) * 1000, 2)
    return record


async def scenario(case, config):
    space = "test-" + uid()
    lose = (case.get("fault") or {}).get("type") == "lost_write_response_once"
    saved, steps = {}, []
    pending = list(case["steps"])
    while pending:
        async with worker(space, config, lose) as client:
            while pending:
                step = pending.pop(0)
                owner, op = step["user_id"], step["operation"]
                row = dict(op=op, owner=owner)
                steps.append(row)
                if op == "restart_application":
                    break
                if op == "message":
                    result = await ask(client, owner, step["session"], step["text"])
                    row.update(result)
                    if "proposal" in row:
                        saved["latest"] = row["proposal"]["id"]
                elif op == "capture_proposal":
                    saved[step["save_as"]] = saved.get("latest")
                elif op in ("remember", "update_memory", "delete_memory"):
                    path = "/memory/" + step["memory_key"]
                    if op == "delete_memory":
                        r = await client.delete(path, headers=headers(owner))
                    else:
                        r = await client.put(path, headers=headers(owner), json={"value": step["value"]})
                    row["result"] = r.raise_for_status().json()
                elif op in ("confirm_proposal", "repeat_confirmation"):
                    proposal = saved.get(step["proposal"])
                    if not proposal:
                        row["status"] = "missing"
                        continue
                    r = await client.post("/confirm", headers=headers(owner), json={
                        "proposal_id": proposal, "idempotency_key": step["idempotency_key"]})
                    row.update(status=r.status_code, result=r.json())
                else:
                    raise ValueError(op)
    async with database() as db:
        traces = [r["trace"] for r in await db.fetch(
            "SELECT trace FROM requests WHERE space=$1 ORDER BY started", space)]
        tickets = [r["body"] for r in await db.fetch("SELECT body FROM tickets WHERE space=$1", space)]
        facts = [dict(r) for r in await db.fetch("""
            SELECT owner,name,version,deleted,value FROM memories WHERE space=$1
        """, space)]
        stale = await db.fetchval("""
            SELECT count(*) FROM memories JOIN memory_vectors USING(space,owner,name)
            WHERE space=$1 AND deleted
        """, space)
    return dict(case=case["case_id"], config=config, space=space, steps=steps,
                traces=traces, tickets=tickets, memories=facts, stale_vectors=stale)


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


CASES = {
    "dev": [1, 2, 3, 7, 8, 10, 11, 13, 16, 17, 19, 21, 23],
    "eval": [1, 2, 3, 7, 8, 11, 13, 16, 17, 19, 21, 23],
}


async def evaluate(split, config, out):
    cases = {c["case_id"]: c for c in read(f"data/cases_{split}.jsonl")}
    for number in CASES[split]:
        case = cases[f"{split}-{number:02}"]
        result = await scenario(case, config)
        print(dump(result), file=out, flush=True)
        print(config, result["case"], *[r.get("answer", "") for r in result["steps"]])


MIX = [
    "Какой у нашей организации тариф?",
    "Есть ли сейчас сбой загрузки файлов у нас?",
    "Какой статус у моего обращения T100?",
    "Сколько версий хранится на Team?",
    "Как восстановить удалённый файл на Starter?",
]


async def load(config, concurrency, out):
    assert concurrency in (1, 4)
    space = "load-" + uid()
    async with worker(space, config) as client:
        async def sample(i, warmup):
            start = time.monotonic()
            row = dict(config=config, concurrency=concurrency, warmup=warmup, n=i, text=MIX[i % len(MIX)],
                       started=start, space=space)
            try:
                row.update(await ask(client, "alice", uid(), row["text"]))
            except httpx.HTTPError as e:
                row.update(end="error", error=type(e).__name__, client_ttft=None,
                           client_ms=round((time.monotonic() - start) * 1000, 2))
            row["finished"] = time.monotonic()
            return row

        rows = [await sample(i, True) for i in range(2)]
        queue = iter(range(10))

        async def consume():
            for i in queue:
                row = await sample(i, False)
                rows.append(row)
                print(i, row["end"], row["client_ms"])

        await asyncio.gather(*(consume() for _ in range(concurrency)))
        for row in rows:
            print(dump(row), file=out)
    measured = [r for r in rows if not r["warmup"]]
    first = [r["client_ttft"] for r in measured if r["client_ttft"] is not None]
    return dict(concurrency=concurrency, requests=len(measured),
                median_ttft_ms=median(first) if first else None,
                median_ms=median(r["client_ms"] for r in measured),
                error_rate=sum(r.get("end") != "done" for r in measured) / len(measured))


async def main(mode, config, concurrency=""):
    assert config in ("baseline", "candidate")
    label = f"{mode}-{config}" + (f"-{concurrency}" if concurrency else "")
    folder = Path("results") / os.getenv("RUN_ID", time.strftime("%Y%m%d-%H%M%S"))
    folder.mkdir(exist_ok=True, parents=True)
    async with httpx.AsyncClient() as client:
        info = (await client.get("http://localhost:8000/health")).raise_for_status().json()
    assert info["model"] != "unavailable" and info["embedding"] != "unavailable" and info["chunks"]
    manifest = dict(code=CODE, settings=CONFIG_ID, corpus=CORPUS, config=config,
                    tools=revision(Path("nimbus/contracts.py")), models=revision(Path("tools/local_models.sh")),
                    state=revision(Path("data/service_state.json")), model=info["model"], embedding=info["embedding"],
                    utc=time.strftime("%FT%TZ", time.gmtime()))
    print(folder / label)
    with (folder / f"{label}.jsonl").open("x") as out:
        if mode == "load":
            manifest["metrics"] = await load(config, int(concurrency), out)
            print(manifest["metrics"])
        else:
            manifest["cases"] = [f"{mode}-{n:02}" for n in CASES[mode]]
            await evaluate(mode, config, out)
    (folder / f"{label}.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
