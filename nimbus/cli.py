import json
import sys
import uuid

import httpx

from .base import headers

BASE = "http://localhost:8000"


def main(args):
    if args == ["health"]:
        print(json.dumps(httpx.get(BASE + "/health", timeout=15).raise_for_status().json(), indent=2))
        return
    owner, op, *params = args
    with httpx.Client(base_url=BASE, headers=headers(owner), timeout=135) as client:
        if op == "ask":
            session, text, *keys = params
            body = dict(session=session, text=text, idempotency_key=keys[0] if keys else uuid.uuid4().hex)
            with client.stream("POST", "/chat", json=body) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        kind = line[7:]
                    if line.startswith("data: "):
                        value = json.loads(line[6:])
                        print(value if kind == "text" else f"\n{kind}: {value}\n", end="", flush=True)
            return
        if op == "remember":
            r = client.put("/memory/" + params[0], json={"value": params[1]})
        elif op == "recall":
            r = client.get("/memory/" + params[0])
        elif op == "forget":
            r = client.delete("/memory/" + params[0])
        elif op == "confirm":
            r = client.post("/confirm", json={"proposal_id": params[0], "idempotency_key": params[1]})
        elif op == "request":
            r = client.get("/requests/" + params[0])
        else:
            raise SystemExit("ask | remember | recall | forget | confirm | request")
        print(r.status_code, r.json())


if __name__ == "__main__":
    main(sys.argv[1:])
