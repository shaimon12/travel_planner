import json
import os
from typing import List, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    PROJECT_NAME: str = "Dayfold API"
    API_V1_STR: str = "/api"
    DEBUG: bool = False

    # Database URL: defaults to SQLite for local dev, overridden by PostgreSQL in production
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./travel_planner.db")

    # JWT Authentication & Security
    SECRET_KEY: str = os.getenv("SECRET_KEY", "")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days

    # CORS Origins
    CORS_ORIGINS: Union[List[str], str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ]

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v):
        if isinstance(v, str):
            raw = v.strip()
            if raw.startswith("["):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        return [
                            str(origin).strip().rstrip("/")
                            for origin in parsed
                            if str(origin).strip().rstrip("/")
                        ]
                except ValueError:
                    pass
            return [
                origin.strip().rstrip("/")
                for origin in raw.split(",")
                if origin.strip().rstrip("/")
            ]
        if isinstance(v, list):
            return [
                str(origin).strip().rstrip("/")
                for origin in v
                if str(origin).strip().rstrip("/")
            ]
        return v

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"


settings = Settings()
