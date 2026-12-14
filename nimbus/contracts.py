from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Service = Literal["upload", "search", "auth"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Empty(Strict):
    pass


class Query(Strict):
    query: str = Field(min_length=1, max_length=1200)


class Passage(Strict):
    document_id: str
    version: int
    chunk_id: int
    text: str


class Account(Strict):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class StatusQuery(Strict):
    service_id: Service


class Status(StatusQuery):
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketQuery(Strict):
    ticket_id: str = Field(pattern=r"^T[0-9A-F]{1,32}$")


class Draft(StatusQuery):
    subject: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=1200)
    priority: Literal["P1", "P2", "P3"]


class Create(Strict):
    proposal_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    draft: Draft


class Ticket(Draft, TicketQuery):
    user_id: str
    tenant_id: str
    status: str


class Message(Strict):
    session: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=1200)
    idempotency_key: str = Field(min_length=1, max_length=96)


class Confirmation(Strict):
    proposal_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    idempotency_key: str = Field(min_length=1, max_length=96)


class Fact(Strict):
    value: str = Field(min_length=1, max_length=400)
