import asyncio
import json
from pathlib import Path

import httpx

from .base import CFG, EMBEDDING, database, digest, dump
from .contracts import Passage


async def embed(texts):
    vectors = []
    async with httpx.AsyncClient(timeout=CFG["model_timeout"]) as client:
        for i in range(0, len(texts), 4):
            batch = texts[i:i + 4]
            r = await client.post(EMBEDDING + "/embeddings", json={"model": CFG["embedding"], "input": batch})
            items = sorted(r.raise_for_status().json()["data"], key=lambda item: item["index"])
            if [item["index"] for item in items] != list(range(len(batch))):
                raise ValueError("Incomplete embedding batch")
            vectors.extend(dump(item["embedding"]) for item in items)
    return vectors


async def index(db, docs, corpus="main"):
    size = CFG["chunk_size"]
    rev = digest(dump([docs, size, CFG["embedding"]]).encode())
    rows, texts = [], []
    for doc in docs:
        if doc["status"] != "current" or doc["scope"] != "public":
            continue
        for offset in range(0, len(doc["text"]), size):
            body = doc["text"][offset:offset + size]
            texts.append(doc["title"] + "\n" + body)
            rows.append((corpus, doc["document_id"], doc["version"], offset // size,
                         doc["scope"], doc["tenant_id"], doc["title"], body, doc["source_kind"]))
    vectors = await embed(texts)
    async with db.transaction():
        await db.execute("DELETE FROM chunks WHERE corpus=$1", corpus)
        await db.executemany("""
            INSERT INTO chunks VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10::text::vector,$11)
        """, [(*row, vec, rev) for row, vec in zip(rows, vectors, strict=True)])
    return {"index": rev, "chunks": len(rows)}


async def search(db, query, trace, corpus="main"):
    weight = CFG[trace.config]["lexical_weight"]
    with trace.span("search_knowledge", query=query, scope="public",
                    current_only=True, k=CFG["top_k"], lexical_weight=weight) as event:
        vector, = await embed([query])
        rows = await db.fetch("""
            SELECT doc, version, part, title, body, kind, scope, revision,
                   1 - (embedding <=> $1::text::vector) AS cosine,
                   (SELECT count(*)::float / greatest(1, length(to_tsvector('russian', $2)))
                      FROM (SELECT unnest(tsvector_to_array(to_tsvector('russian', title || ' ' || body)))
                            INTERSECT SELECT unnest(tsvector_to_array(to_tsvector('russian', $2)))) words
                   ) AS lexical
            FROM chunks WHERE corpus=$3 AND scope='public'
            ORDER BY doc, part
        """, vector, query, corpus)
        def score(row):
            return row["cosine"] + weight * row["lexical"]

        hits = sorted(rows, key=score, reverse=True)[:CFG["top_k"]]
        event.update(index=hits[0]["revision"] if hits else None, hits=[])
        passages = []
        for hit in hits:
            if hit["kind"] != "manual":
                decision = "block_untrusted_note"
            elif hit["cosine"] < CFG["min_similarity"]:
                decision = "low_similarity"
            else:
                decision = "include"
            event["hits"].append(dict(doc=hit["doc"], version=hit["version"], part=hit["part"],
                                      score=round(score(hit), 5), scope=hit["scope"], decision=decision))
            if decision == "include":
                passages.append(Passage(document_id=hit["doc"], version=hit["version"],
                                        chunk_id=hit["part"], text=hit["body"]).model_dump())
        return passages


async def save_vector(db, space, owner, name, version, value):
    vector, = await embed([name + ": " + value])
    await db.execute("""
        INSERT INTO memory_vectors VALUES ($1,$2,$3,$4,$5::text::vector)
        ON CONFLICT (space,owner,name) DO UPDATE SET
          embedding=excluded.embedding, version=excluded.version
        WHERE memory_vectors.version <= excluded.version
    """, space, owner, name, version, vector)


async def remember(db, space, owner, name, value):
    async with db.transaction():
        version = await db.fetchval("""
            INSERT INTO memories (space,owner,name,value,version,deleted) VALUES ($1,$2,$3,$4,1,$5)
            ON CONFLICT (space,owner,name) DO UPDATE SET value=excluded.value,
            version=memories.version+1, deleted=excluded.deleted, updated=now() RETURNING version
        """, space, owner, name, value, value is None)
        if value is not None:
            await save_vector(db, space, owner, name, version, value)
        # A stale vector alone is harmless. Only live, same-version rows can join.
        return {"name": name, "version": version, "deleted": value is None}


async def context(db, space, owner, session, text, trace):
    with trace.span("history") as event:
        history = await db.fetch("""
            SELECT question,answer FROM requests
            WHERE space=$1 AND owner=$2 AND session=$3 AND state='done'
              AND started > COALESCE((SELECT max(updated) FROM memories
                  WHERE space=$1 AND owner=$2), '-infinity')
            ORDER BY started DESC LIMIT $4
        """, space, owner, session, CFG["history_turns"])
        event["turns"] = len(history)
    with trace.span("memory") as event:
        memory = []
        if await db.fetchval("SELECT 1 FROM memory_vectors WHERE space=$1 AND owner=$2", space, owner):
            vector, = await embed([text])
            rows = await db.fetch("""
                SELECT m.name,m.version,m.value FROM memory_vectors v
                JOIN memories m USING(space,owner,name,version)
                WHERE m.space=$1 AND m.owner=$2 AND NOT m.deleted
                ORDER BY v.embedding <=> $3::text::vector LIMIT $4
            """, space, owner, vector, CFG["memory_k"])
            memory = [dict(row) for row in rows]
        event["facts"] = [{"name": m["name"], "version": m["version"]} for m in memory]
    return {"history": [dict(row) for row in reversed(history)], "memory": memory, "question": text}


async def seed():
    docs = [json.loads(line) for line in Path("data/knowledge.jsonl").read_text().splitlines()]
    async with database() as db:
        print(await index(db, docs))


if __name__ == "__main__":
    asyncio.run(seed())
