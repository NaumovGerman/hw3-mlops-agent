CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    corpus text, doc text, version int, part int, scope text, tenant text,
    title text, body text, kind text, embedding vector(1024), revision text,
    PRIMARY KEY (corpus, doc, version, part)
);
CREATE TABLE IF NOT EXISTS memories (
    space text, owner text, name text, value text, version int,
    deleted bool, updated timestamptz DEFAULT now(),
    PRIMARY KEY (space, owner, name)
);
CREATE TABLE IF NOT EXISTS memory_vectors (
    space text, owner text, name text, version int, embedding vector(1024),
    PRIMARY KEY (space, owner, name)
);
CREATE TABLE IF NOT EXISTS requests (
    id text PRIMARY KEY, space text, owner text, session text, idem text,
    question text, answer text, proposal jsonb, state text, config text, trace jsonb,
    started timestamptz DEFAULT now(), UNIQUE (space, owner, idem)
);
CREATE UNIQUE INDEX IF NOT EXISTS busy ON requests(space, owner, session) WHERE state='running';
CREATE TABLE IF NOT EXISTS proposals (
    id text PRIMARY KEY, space text, owner text, session text, draft jsonb,
    valid bool DEFAULT true, ticket jsonb, idem text,
    UNIQUE (space, owner, idem)
);
CREATE TABLE IF NOT EXISTS tickets (
    space text, id text, owner text, proposal text, body jsonb,
    PRIMARY KEY (space, id), UNIQUE (space, owner, proposal)
);
