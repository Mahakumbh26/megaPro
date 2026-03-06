"""Run cropdata table migration."""
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL", "")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg2://", 1)

migration_path = Path(__file__).parent / "migrations" / "create_cropdata_table.sql"
sql = migration_path.read_text()

engine = create_engine(DATABASE_URL)
for stmt in sql.split(";"):
    stmt = stmt.strip()
    if stmt and not stmt.startswith("--") and "CREATE" in stmt.upper():
        with engine.connect() as conn:
            conn.execute(text(stmt))
            conn.commit()
        print(f"Executed: {stmt[:80]}...")
print("Migration complete.")
