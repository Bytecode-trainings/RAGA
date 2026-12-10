#!/bin/bash
# RAG Studio launcher for macOS. Double-click this file (or run: ./start_mac.command).
cd "$(dirname "$0")" || exit 1
exec bash ./start_linux.sh "$@"
