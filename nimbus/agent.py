import asyncio
import json
import os
import re
from typing import Literal

import httpx
from pydantic import Field

from . import store
from .base import CFG, DOMAIN, LLM, digest, dump, headers
from .contracts import Account, Create, Draft, Empty, Query, Status, StatusQuery, Strict, Ticket, TicketQuery


class Plan(Strict):
    actions: list[Literal["search_knowledge", "get_account", "get_ticket", "status:auth", "status:upload",
                          "status:search", "draft:upload", "draft:search", "draft:auth"]] = Field(max_length=5)


class Limit(Exception):
    pass


def prompt(system, context):
    # Drop whole items only. A tool response and the user's question must fit.
    while True:
        text = dump(context)
        if len((system + text).encode()) <= CFG["max_input_bytes"]:
            return [{"role": "system", "content": system}, {"role": "user", "content": text}]
        if context["history"]:
            context["history"].pop(0)
        elif context["memory"]:
            context["memory"].pop()
        elif len(context.get("search_knowledge", [])) > 1:
            context["search_knowledge"].pop()
        else:
            raise Limit("Размер контекста")


def transient(error):
    return isinstance(error, httpx.TransportError) or (
        isinstance(error, httpx.HTTPStatusError) and
        (error.response.status_code == 429 or error.response.status_code >= 500))


async def generate(client, trace, context, stage):
    planning = stage == "plan"
    prompts = CFG["prompts"]
    system = prompts[stage]
    if not planning:
        if context.get("search_knowledge"):
            sources = " ".join(f"[{p['document_id']}@{p['version']}]" for p in context["search_knowledge"])
            system += "\n" + prompts["with_sources"].format(sources=sources)
        else:
            system += " " + prompts["without_sources"]
    messages = prompt(system, context)
    payload = dict(model=CFG["model"], messages=messages, stream=True, temperature=CFG["temperature"],
                   seed=CFG["seed"], max_tokens=CFG[stage + "_tokens"])
    if planning:
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "plan", "strict": True, "schema": Plan.model_json_schema(),
        }}
    for attempt in range(CFG["retries"] + 1):
        pieces = []
        try:
            with trace.span("llm", stage=stage, model=CFG["model"], prompt=digest(system.encode()),
                            messages=messages, retry=attempt) as span:
                async with client.stream("POST", LLM + "/chat/completions", json=payload,
                                         timeout=CFG["model_timeout"]) as response:
                    span["http"] = response.status_code
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line == "data: [DONE]":
                            break
                        if not line.startswith("data: "):
                            continue
                        choice = json.loads(line[6:])["choices"][0]
                        token = choice["delta"].get("content")
                        if token:
                            pieces.append(token)
                            if not planning:
                                yield token
                        if choice.get("finish_reason") == "length":
                            raise Limit("Лимит вывода")
                        if choice.get("finish_reason") == "stop":
                            text = "".join(pieces)
                            if not text.strip():
                                raise ValueError("Empty response")
                            if planning:
                                span["plan"] = Plan.model_validate_json(text).actions
                                yield span["plan"]
                            return
                    raise httpx.ReadError("incomplete stream")
        except httpx.HTTPError as error:
            if not transient(error) or (pieces and not planning) or attempt >= CFG["retries"]:
                raise
            await asyncio.sleep(.2)


async def remote(client, trace, space, owner, name, args, lose=False):
    request_headers = {**headers(owner), "X-Service-Key": os.environ["SERVICE_KEY"], "X-Space": space}
    body = None
    if name == "get_account":
        Empty.model_validate(args)
        path, schema = "/account", Account
    elif name == "get_service_status":
        path, schema = "/status/" + StatusQuery.model_validate(args).service_id, Status
    elif name == "get_ticket":
        path, schema = "/tickets/" + TicketQuery.model_validate(args).ticket_id, Ticket
    elif name == "create_ticket":
        path, schema = "/tickets", Ticket
        body = Create.model_validate(args).model_dump()
        if lose:
            request_headers["X-Lose-Response"] = "true"
    else:
        raise ValueError("Unknown tool")
    for attempt in range(CFG["retries"] + 1):
        try:
            with trace.span(name, args=args, retry=attempt) as span:
                r = await client.request("POST" if body else "GET", DOMAIN + path, headers=request_headers,
                                         json=body, timeout=CFG["tool_timeout"])
                span["http"] = r.status_code
                if name == "get_ticket" and r.status_code == 404:
                    span["status"] = "denied"
                    span["result"] = {"error": "Нет доступа или обращение не найдено"}
                    return span["result"]
                result = schema.model_validate(r.raise_for_status().json()).model_dump()
                span["result"] = result
                return result
        except httpx.HTTPError as error:
            if not transient(error) or attempt >= CFG["retries"]:
                raise
            await asyncio.sleep(.1)


async def run(db, client, trace, space, owner, message, corpus):
    ctx = await store.context(db, space, owner, message.session, message.text, trace)
    yield "progress", "planning"
    plans = [plan async for plan in generate(client, trace, ctx, "plan")]
    actions = plans[0].copy()
    if any(a.startswith("status:") for a in actions) and "get_account" not in actions:
        actions.insert(0, "get_account")
    if len(actions) > CFG["max_tools"] or len(set(actions)) != len(actions):
        raise Limit("Повтор инструмента или превышение числа шагов")
    for action in actions:
        op, _, arg = action.partition(":")
        yield "progress", action
        if op == "draft":
            with trace.span("prepare_ticket", service=arg):
                draft = Draft(service_id=arg, subject=message.text[:100], description=message.text, priority="P2")
            yield "proposal", draft.model_dump()
            yield "text", "Черновик готов. Проверьте текст и отдельно подтвердите отправку."
            return
        if op == "search_knowledge":
            query = Query(query=message.text)
            ctx[op] = await store.search(db, query.query, trace, corpus)
        elif op == "get_ticket":
            match = re.search(r"\bT[0-9A-F]{1,32}\b", message.text.upper())
            if not match:
                yield "text", "Уточните номер обращения."
                return
            ctx[op] = await remote(client, trace, space, owner, op, {"ticket_id": match[0]})
            if "error" in ctx[op]:
                yield "text", ctx[op]["error"]
                return
        elif op == "status":
            status = await remote(client, trace, space, owner, "get_service_status", {"service_id": arg})
            ctx[action] = status
            incident = f", {status['incident_id']}" if status["incident_id"] else ""
            yield "text", f"{status['service_id']}/{status['region']} — {status['status']}{incident}.\n"
        else:
            ctx[op] = await remote(client, trace, space, owner, op, {})
    async for token in generate(client, trace, ctx, "answer"):
        yield "text", token
