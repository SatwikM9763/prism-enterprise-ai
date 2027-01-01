#!/bin/sh
# Double-click this file in Finder to open the PRISM search page.
cd "$(dirname "$0")/.." || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "The project's .venv folder is missing. Follow Quick start in README.md first."
  exit 1
fi
# Written answers use the Ollama app. Open it quietly if it is not running yet.
if ! curl -s -o /dev/null -m 2 http://127.0.0.1:11434; then
  open -ga Ollama 2>/dev/null || echo "Install Ollama from ollama.com to get written answers."
fi
exec .venv/bin/python web/app.py
