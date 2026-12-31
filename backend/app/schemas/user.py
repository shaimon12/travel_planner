import uuid
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field

ConsentTypeLiteral = Literal[
    "tos",
    "privacy_policy",
    "community_guidelines",
    "age_18_plus_attestation",
    "solo_matching_opt_in",
    "push_notifications",
]
SourcePlatformLiteral = Literal["web", "ios", "android"]
DeletionChannelLiteral = Literal["in_app_ios", "in_app_android", "web_form"]
DEFAULT_POLICY_VERSION = "2026-04"


class UserBase(BaseModel):
    display_name: Optional[str] = None
    email: Optional[EmailStr] = None


class UserCreate(BaseModel):
    email: EmailStr
    password: str
    display_name: Optional[str] = None
    name: Optional[str] = None
    guest_trip_id: Optional[str] = None
    accepted_policies: Optional[bool] = None
    policy_version: Optional[str] = Field(default=None, max_length=32)
    source_platform: SourcePlatformLiteral = "web"

    def resolved_display_name(self, fallback_email: str) -> str:
        raw = (self.display_name or self.name or "").strip()
        if raw:
            return raw
        return fallback_email.split("@")[0].title()


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserResponse(BaseModel):
    id: uuid.UUID
    email: Optional[EmailStr] = None
    display_name: str
    handle: Optional[str] = None
    role: str = "user"
    status: str = "active"
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class TokenData(BaseModel):
    user_id: Optional[str] = None
    email: Optional[str] = None


class ConsentCreate(BaseModel):
    consent_type: ConsentTypeLiteral
    policy_version: str = Field(default=DEFAULT_POLICY_VERSION, min_length=1, max_length=32)
    source_platform: SourcePlatformLiteral = "web"


class ConsentResponse(BaseModel):
    id: uuid.UUID
    consent_type: str
    policy_version: str
    source_platform: str
    accepted_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AccountDeleteRequest(BaseModel):
    password: Optional[str] = None
    confirm_text: str
    requested_via: DeletionChannelLiteral = "web_form"


class AccountDeleteResponse(BaseModel):
    status: str = "deleted"
    deletion_request_id: uuid.UUID
    message: str


class PublicDeletionRequestCreate(BaseModel):
    email: EmailStr
    notes: Optional[str] = Field(default=None, max_length=500)


class PublicDeletionRequestResponse(BaseModel):
    status: str = "received"
    message: str
