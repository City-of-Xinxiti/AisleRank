"""Infrastructure response formats; no business results are synthesized."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str
    version: str
    implementation: Literal["tfidf", "bm25", "hybrid", "elastic", "indexed"] = "tfidf"
    catalog_ready: bool = False
    record_count: int = 0


class ValidationIssue(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    issues: list[ValidationIssue] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorDetail
    request_id: str
