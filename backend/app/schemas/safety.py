"""Pydantic schemas for Trust, Safety, Blocking, Keyword Filters, and CSAE Reporting."""
import uuid
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ReportTargetTypeLiteral = Literal["user", "hangout", "message", "solo_profile"]
ReportReasonLiteral = Literal[
    "csae_suspected",
    "underage_user",
    "harassment",
    "hate_or_explicit",
    "unsafe_meetup",
    "spam_scam",
    "impersonation",
    "other",
]
ReportSeverityLiteral = Literal["normal", "high", "critical_csae"]


class BlockCreate(BaseModel):
    blocked_user_id: Optional[uuid.UUID] = None
    handle: Optional[str] = Field(default=None, min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_target(self) -> "BlockCreate":
        if self.blocked_user_id is None and not (self.handle and self.handle.strip()):
            raise ValueError("Either blocked_user_id or handle must be provided.")
        return self


class BlockedUserResponse(BaseModel):
    blocked_user_id: uuid.UUID
    display_name: str
    handle: Optional[str] = None
    created_at: datetime
    locked_dm_threads: int = 0


class KeywordFilterCreate(BaseModel):
    keyword: str = Field(..., min_length=1, max_length=64)

    @field_validator("keyword")
    @classmethod
    def normalize_keyword(cls, v: str) -> str:
        normalized = v.strip().lower()
        if len(normalized) < 2 or len(normalized) > 40:
            raise ValueError("Keyword must be between 2 and 40 characters.")
        return normalized


class KeywordFilterResponse(BaseModel):
    id: uuid.UUID
    keyword: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class SafetyReportCreate(BaseModel):
    target_type: ReportTargetTypeLiteral
    target_id: uuid.UUID
    reason: ReportReasonLiteral
    reporter_notes: Optional[str] = Field(default=None, max_length=2000)
    reported_user_id: Optional[uuid.UUID] = None


class SafetyReportResponse(BaseModel):
    id: uuid.UUID
    target_type: str
    target_id: uuid.UUID
    reason: str
    severity: str
    status: str
    sla_due_at: Optional[datetime] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class MySafetyReportItem(BaseModel):
    id: uuid.UUID
    target_type: str
    reason: str
    severity: str
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
