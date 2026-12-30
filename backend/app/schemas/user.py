import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, EmailStr


class UserBase(BaseModel):
    display_name: Optional[str] = None
    email: Optional[EmailStr] = None


class UserCreate(BaseModel):
    email: EmailStr
    password: str
    display_name: Optional[str] = None
    name: Optional[str] = None
    guest_trip_id: Optional[str] = None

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
