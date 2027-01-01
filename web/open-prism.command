#!/bin/sh
# Double-click this file in Finder to open the PRISM search page.
cd "$(dirname "$0")/.." || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "The project's .venv folder is missing. Follow Quick start in README.md first."
  exit 1
fi
exec .venv/bin/python web/app.py
