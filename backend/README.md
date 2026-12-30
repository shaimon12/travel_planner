# Dayfold — Backend API

FastAPI backend for **Dayfold**, a deterministic, weather-aware travel planner.

## Architecture
- **Framework**: FastAPI (Python 3.11+)
- **ORM / Persistence**: SQLAlchemy 2.0 + Alembic with PostgreSQL (Neon Free compatible, extension-free) and SQLite for local development/testing
- **Planning Engine**: Deterministic spatial clustering, route ordering, and weather-aware day scheduling
- **External Services**: Open-Meteo Weather API & OpenStreetMap / Overpass POI data

## Project Structure
```
backend/
├── alembic/                 # Database migrations
├── app/
│   ├── main.py              # Application entrypoint & CORS configuration
│   ├── core/                # Settings, security, & database session lifecycle
│   ├── models/              # SQLAlchemy 2.0 database entities
│   ├── schemas/             # Pydantic validation & response schemas
│   ├── routers/             # FastAPI REST endpoints (health, auth, trips)
│   └── services/            # Weather integration & deterministic planning services
├── data/seed/               # Committed deterministic city POI seed snapshots
├── scripts/                 # Seeding and maintenance utilities
├── tests/                   # Pytest suite
├── requirements.txt         # Production dependencies
├── requirements-dev.txt     # Development & testing dependencies
└── .env.example             # Environment variable template
```

## Setup & Running Locally

1. Create and activate a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements-dev.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and configure DATABASE_URL and JWT_SECRET_KEY
```

4. Run the server:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Interactive Swagger docs are available at `http://localhost:8000/docs`.
