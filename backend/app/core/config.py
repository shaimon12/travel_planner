import json
import os
from typing import List, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "AI Travel Planner Pro"
    API_V1_STR: str = "/api"
    DEBUG: bool = True
    
    # Database URL: default to SQLite for seamless local dev, easily overridden by PostgreSQL
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./travel_planner.db")

    # JWT Authentication & Security - strictly loaded from environment variable
    SECRET_KEY: str = os.getenv("SECRET_KEY", "")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days

    # Optional Fast Free-Tier Provider (Groq) — tried first when configured, with OpenRouter failover
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_BASE_URL: str = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    GROQ_ANALYTICS_MODEL: str = os.getenv("GROQ_ANALYTICS_MODEL", "openai/gpt-oss-20b")

    # LLM Settings (OpenRouter Auto-Routing Free Endpoint / OpenAI SDK)
    OPENROUTER_API_KEY: str = (
        os.getenv("OPENROUTER_API_KEY", "")
        or os.getenv("OPENAI_API_KEY", "")
        or os.getenv("GEMINI_API_KEY", "")
    )
    OPENROUTER_BASE_URL: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    PRIMARY_MODEL: str = os.getenv("PRIMARY_MODEL", "openrouter/free")

    # Backwards compatibility aliases
    OPENAI_API_KEY: str = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    LLM_MODEL: str = os.getenv("PRIMARY_MODEL", "openrouter/free")
    GEMINI_API_KEY: str = os.getenv("OPENROUTER_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("PRIMARY_MODEL", "openrouter/free")
    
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
