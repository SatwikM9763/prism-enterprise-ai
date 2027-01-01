# PRISM search page

A local web page for asking PRISM questions. It writes a short answer and shows the policy sentence behind it. Below that, you can compare three ways to search: by the same words, by meaning, and both together. The scores at the bottom come from the saved files in `reports/`.

Written answers need the Ollama app and its `qwen3:4b` model. An answer usually takes 5 to 20 seconds.

Searching by meaning needs the extra packages from the main README. Without them, the page offers keyword search only.

## Open it

On a Mac, double-click `open-prism.command` in this folder. Or run this from the project folder:

```bash
.venv/bin/python web/app.py
```

Do not open `index.html` directly. It is only the front of the page, and the search needs `app.py` running behind it.

The page opens at http://127.0.0.1:8127. Keep the Terminal window open while you use it, and press Control + C there to stop.

## Files

| File | What it does |
|---|---|
| `app.py` | Runs the search, writes the answers and serves the page, on this computer only |
| `index.html` | The page you see |
| `open-prism.command` | Starts `app.py` with a double-click |
| `test_app.py` | Tests: `.venv/bin/python -m pytest web` |

Nothing in `src/prism` depends on this folder.
