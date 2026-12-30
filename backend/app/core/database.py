import logging
from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import settings

logger = logging.getLogger(__name__)


def normalize_database_url(raw_url: str) -> str:
    """
    Normalizes postgres:// and bare postgresql:// URLs to use psycopg2 when psycopg2
    is installed and psycopg (v3) is not, ensuring compatibility across SQLAlchemy 2.0 and 2.1+.
    """
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    if url.startswith("postgresql://"):
        try:
            import psycopg  # noqa: F401
        except ImportError:
            url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


def create_db_engine(database_url: str, *, echo: bool = False):
    """Creates a SQLAlchemy engine configured for SQLite or PostgreSQL."""
    db_url = normalize_database_url(database_url)
    if db_url.startswith("sqlite"):
        eng = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            echo=echo,
        )

        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return eng

    return create_engine(
        db_url,
        pool_pre_ping=True,
        pool_recycle=300,
        pool_size=10,
        max_overflow=20,
        echo=echo,
    )


db_url = normalize_database_url(settings.DATABASE_URL)
engine = create_db_engine(db_url, echo=settings.DEBUG)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency yielding an active SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Startup hook; database schema migrations are managed explicitly via Alembic."""
    import app.models  # noqa: F401

    logger.info("Database schema migrations are managed by Alembic; skipping runtime DDL.")
