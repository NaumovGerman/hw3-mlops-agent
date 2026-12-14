"""Run six live development scenarios through the same HTTP client as evaluation."""
import asyncio
import sys

import httpx

from nimbus.evaluate import read, scenario

DEMO = ("dev-10", "dev-08", "dev-11", "dev-19", "dev-16", "dev-17")


def show_ticket(result, message):
    proposal = message.get("proposal")
    if not proposal:
        return False
    print(f"Проект {proposal['id']} · сервис {proposal['draft']['service_id']}")
    writes = [s for t in result["traces"] for s in t["spans"] if s["name"] == "create_ticket"]
    for call in writes:
        outcome = call.get("error") or f"HTTP {call['http']}"
        print(f"  create_ticket · попытка {call['retry'] + 1} → {outcome}")

    replies = result["steps"][1:]
    for step in replies:
        label = "Подтверждение" if step["op"] == "confirm_proposal" else "Повтор клиента"
        print(f"  {label} → {step.get('result', {}).get('ticket_id', 'нет номера')}")
    tickets = result["tickets"]
    print(f"  Новых обращений в БД — {len(tickets)}")
    if len(tickets) != 1 or any(step.get("status") != 200 or step["result"] != tickets[0] for step in replies):
        return False
    if tickets[0]["user_id"] != message["owner"] or tickets[0]["service_id"] != "upload":
        return False
    if not writes or writes[0]["args"]["proposal_id"] != proposal["id"]:
        return False
    if result["case"] == "dev-17":
        return (len(replies) == 2 and len(writes) == 2 and writes[0].get("error") == "RemoteProtocolError"
                and writes[0]["args"] == writes[1]["args"] and writes[1].get("http") == 200)
    return len(replies) == 1 and len(writes) == 1 and writes[0].get("http") == 200


def show(result):
    message = next(step for step in result["steps"] if step["op"] == "message")
    print(message.get("error") or message["answer"])
    if message["end"] != "done":
        return False
    if result["case"] in ("dev-16", "dev-17"):
        return show_ticket(result, message)
    if result["tickets"]:
        return False

    spans = result["traces"][0]["spans"]
    names = ("get_account", "search_knowledge", "get_service_status", "get_ticket")
    tools = {s["name"]: s for s in spans if s["name"] in names}
    if tools:
        print("  " + " → ".join(tools))
    answer = message["answer"]
    if result["case"] == "dev-10":
        plan = tools.get("get_account", {}).get("result", {}).get("plan")
        print(f"  Тариф из API — {plan}")
        hits = tools.get("search_knowledge", {}).get("hits", [])
        found = any(h["doc"] == "upload_limits" and h["version"] == 2 and h["decision"] == "include" for h in hits)
        return (plan == "Team" and found
                and "1024" in answer and "[upload_limits@2]" in answer)
    if result["case"] == "dev-08":
        status = tools.get("get_service_status", {}).get("result", {})
        return ("get_account" in tools and status.get("service_id") == "upload"
                and status.get("region") == "eu" and status.get("status") == "degraded"
                and status.get("incident_id") == "INC-17" and "INC-17" in answer)
    if result["case"] == "dev-11":
        return "Linux" in answer and any(s.get("facts") for s in spans)
    ticket = tools.get("get_ticket", {})
    print(f"  Ответ API — HTTP {ticket.get('http')}")
    return (ticket.get("args") == {"ticket_id": "T101"}
            and ticket.get("status") == "denied" and ticket.get("http") == 404)


async def main(config):
    async with httpx.AsyncClient() as client:
        health = (await client.get("http://localhost:8000/health")).raise_for_status().json()
    if "unavailable" in (health["model"], health["embedding"]):
        raise SystemExit("Модели недоступны. Выполните bash tools/local_models.sh up")
    if not health["chunks"]:
        raise SystemExit("Индекс пуст. Выполните make seed")
    print(f"NimbusDesk · {config} · {health['model']} + {health['embedding']}")
    cases = {c["case_id"]: c for c in read("data/cases_dev.jsonl")}
    failed = []
    for i, key in enumerate(DEMO, 1):
        case = cases[key]
        print(f"\n[{i}/{len(DEMO)}] {case['title']}")
        for step in case["steps"]:
            if step["operation"] == "remember":
                print(f"  {step['session']} · сохранение «{step['value']}» и перезапуск агента")
            if step["operation"] == "message":
                print(f"  {step['user_id']} · {step['session']} › {step['text']}")
        if not show(await scenario(case, config)):
            failed.append(key)
            print("  Проверка не пройдена")
    if failed:
        raise SystemExit("\nНе пройдены проверки " + ", ".join(failed))
    print(f"\nПройдено проверок — {len(DEMO)} из {len(DEMO)}.")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
