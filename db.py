from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
import os
from dotenv import load_dotenv

# Load environment variables from .env file
from pathlib import Path
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

# 🔹 Database configuration from environment variables
# Falls back to localhost values if not set (for local development)
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "Admin")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "villages")

# Alternative: Use DATABASE_URL directly if provided (Railway provides this)
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"postgres://postgres:5Ba2EBba5b5BFF15FEDE1f364DDB32f5@trolley.proxy.rlwy.net:26603/railway"
)
# Do NOT print DATABASE_URL - it contains credentials and would appear in Railway logs
# Railway provides DATABASE_URL with postgres://, convert to postgresql+psycopg2://
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg2://", 1)

# SQLAlchemy engine - pool settings for faster connection reuse on Railway
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)

# Session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Base class for models
Base = declarative_base()

# Dependency for FastAPI
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
