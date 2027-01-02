# PRISM search page

A local web page for asking PRISM questions. It writes a short answer and shows the policy sentence behind it. Below that, you can compare three ways to search: by the same words, by meaning, and both together. You can also choose a photo or PDF of a receipt. PRISM lists the shop, date, items and total, checks the sum, and compares the receipt with the policy limits. Each result is marked as a problem, a disagreement between policies, something to check, or a fit, with the policy rule behind it. You can also add a policy PDF. PRISM lists the sections it found and uses the file in its answers until you remove it. The copy stays in the `added-policies` folder, which Git ignores. Removing a policy deletes that copy, not your original. The scores at the bottom come from the saved files in `reports/`.

Written answers need the Ollama app and its `qwen3:4b` model. An answer usually takes 5 to 45 seconds, and a hard question can take over a minute.

Reading a receipt takes a few seconds and also uses the model. Reading receipts and PDFs works only on a Mac with Apple's command line tools.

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
| `app.py` | Runs the search, writes the answers, reads and checks receipts, adds and removes policy PDFs, and serves the page, on this computer only |
| `index.html` | The page you see |
| `open-prism.command` | Starts `app.py` with a double-click |
| `test_app.py` | Tests: `.venv/bin/python -m pytest web` |

Nothing in `src/prism` depends on this folder.
