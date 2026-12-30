from contextlib import asynccontextmanager
from typing import List, Union
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.core.config import settings
from app.core.database import init_db
from app.core.limiter import limiter
from app.routers import api_router


def parse_cors_origins(raw_origins: Union[str, List[str]]) -> List[str]:
    """Parse comma-separated or list CORS origins, stripping whitespace and trailing slashes."""
    if isinstance(raw_origins, str):
        candidates = raw_origins.split(",")
    else:
        candidates = []
        for entry in raw_origins:
            if isinstance(entry, str):
                candidates.extend(entry.split(","))

    parsed: List[str] = []
    for candidate in candidates:
        origin = candidate.strip().rstrip("/")
        if origin and origin not in parsed:
            parsed.append(origin)
    return parsed

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context for startup and shutdown hooks."""
    # Ensure all database tables exist on startup
    init_db()
    yield

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Scalable, investor-ready SaaS backend for AI Travel Planner Pro.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Attach SlowAPI Limiter to application state
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

# Graceful RateLimitExceeded JSON handler
@app.exception_handler(RateLimitExceeded)
async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={
            "detail": f"Rate limit exceeded ({exc.detail}). Please wait a minute before making more requests.",
            "error": "rate_limit_exceeded",
        },
    )

# Configure Cross-Origin Resource Sharing (CORS) for React frontend
# Explicitly allowing BYOK headers (X-API-Key, X-Base-URL, X-Model-Name) for preflight OPTIONS checks
cors_origins = parse_cors_origins(settings.CORS_ORIGINS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=[
        "*",
        "Content-Type",
        "Authorization",
        "X-API-Key",
        "X-Base-URL",
        "X-Model-Name",
        "x-api-key",
        "x-base-url",
        "x-model-name",
    ],
    expose_headers=["*"],
)

# Register API routes under /api
app.include_router(api_router, prefix=settings.API_V1_STR)


@app.get("/health")
def health():
    """Lightweight zero-DB keep-alive health endpoint (keeps Render warm without waking Neon)."""
    return {"status": "ok"}


@app.get("/")
def root():
    """Root status endpoint."""
    return {
        "service": settings.PROJECT_NAME,
        "version": "1.0.0",
        "docs": "/docs",
        "health": f"{settings.API_V1_STR}/health",
        "status": "online"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

