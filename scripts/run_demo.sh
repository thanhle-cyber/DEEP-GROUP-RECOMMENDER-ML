#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

if [[ ! -x .venv/bin/python ]]; then
  echo "Missing .venv. Follow the installation section in README.md." >&2
  exit 1
fi

echo "Start the API in this terminal:"
echo "  .venv/bin/python -m uvicorn backend.app.main:app --reload --port 8000"
echo
echo "Then start the frontend in another terminal:"
echo "  cd frontend && npm run dev"
