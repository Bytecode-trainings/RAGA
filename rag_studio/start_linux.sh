#!/bin/bash
# RAG Studio launcher for macOS and Linux.
# First run: creates a private Python environment (.venv) and installs the packages.
# Every run: starts the app and opens http://127.0.0.1:5050 in your browser.
cd "$(dirname "$0")" || exit 1

PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo ""
  echo "  Python 3.10 or newer was not found."
  echo "  Install it from https://www.python.org/downloads/ and run this script again."
  echo ""
  read -r -p "Press Enter to close..." _; exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "First-time setup: creating the Python environment with $($PY --version)..."
  "$PY" -m venv .venv || { echo "Could not create .venv. On Ubuntu/Debian run: sudo apt install python3-venv"; read -r -p "Press Enter to close..." _; exit 1; }
fi
if [ ! -f ".venv/.installed" ] || [ requirements.txt -nt ".venv/.installed" ]; then
  echo "Installing packages (needs internet, takes 1-3 minutes the first time)..."
  .venv/bin/python -m pip install --upgrade pip -q
  .venv/bin/python -m pip install -r requirements.txt || { echo "Package install failed. Check your internet connection and try again."; read -r -p "Press Enter to close..." _; exit 1; }
  touch .venv/.installed
fi
[ -f .env ] || cp .env.example .env

echo ""
echo "  Starting RAG Studio... your browser will open at http://127.0.0.1:${PORT:-5050}"
echo "  Keep this window open while you use the app. Press Ctrl+C to stop."
echo ""
.venv/bin/python app.py
