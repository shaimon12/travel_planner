import os
import sys
from pathlib import Path

# Ensure backend/ is importable and isolate tests from any local .env database URL
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["DEBUG"] = "true"
os.environ.setdefault(
    "SECRET_KEY", "test-only-dayfold-secret-key-at-least-32-chars-long"
)
