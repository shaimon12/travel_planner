#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"

# Pick backend virtual environment Python if present, else fallback to python3
if [[ -x "$BACKEND_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$BACKEND_DIR/.venv/bin/python"
  ALEMBIC_BIN="$BACKEND_DIR/.venv/bin/alembic"
  UVICORN_BIN="$BACKEND_DIR/.venv/bin/uvicorn"
else
  PYTHON_BIN="python3"
  ALEMBIC_BIN="alembic"
  UVICORN_BIN="uvicorn"
fi

# Strictly isolated local SQLite settings — NEVER reads or modifies .env or remote Neon DB
export DATABASE_URL="sqlite:///./.local_dev.db"
export DEBUG="true"
export SECRET_KEY="dayfold-local-dev-secret-key-not-for-production-32chars"
export CORS_ORIGINS="http://localhost:5173,http://127.0.0.1:5173"

echo "==> Preparing isolated local SQLite database at backend/.local_dev.db"
(
  cd "$BACKEND_DIR"
  "$ALEMBIC_BIN" upgrade head
  "$PYTHON_BIN" scripts/seed_destinations.py --from-json
)

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  echo ""
  echo "==> Shutting down Dayfold local preview..."
  if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
  wait "$FRONTEND_PID" 2>/dev/null || true
  wait "$BACKEND_PID" 2>/dev/null || true
}

trap cleanup INT TERM EXIT

echo "==> Starting FastAPI backend on http://127.0.0.1:8000"
(
  cd "$BACKEND_DIR"
  exec "$UVICORN_BIN" app.main:app --host 127.0.0.1 --port 8000 --reload
) &
BACKEND_PID=$!

echo "==> Starting Vite frontend on http://localhost:5173"
(
  cd "$FRONTEND_DIR"
  VITE_API_URL="" exec npm run dev
) &
FRONTEND_PID=$!

echo ""
echo "============================================================"
echo "  Dayfold Local Preview Ready (Isolated SQLite DB)"
echo "  Frontend: http://localhost:5173"
echo "  API Docs: http://127.0.0.1:8000/docs"
echo "  Press Ctrl+C to stop both servers."
echo "============================================================"
echo ""

wait
