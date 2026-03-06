#!/bin/sh
# Railway: PORT is injected at runtime; must expand in shell
exec python -m uvicorn main:app --host 0.0.0.0 --port "${PORT:-8080}"
