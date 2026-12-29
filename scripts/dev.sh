#!/bin/sh
# Run the engine's API and the web page together. Open http://localhost:3000
cd "$(dirname "$0")/.."
. .venv/bin/activate
uvicorn api.main:app --port 8000 &
API=$!
trap 'kill $API' EXIT
cd web && npm run dev
