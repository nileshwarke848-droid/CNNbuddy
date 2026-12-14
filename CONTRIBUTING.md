# Contributing to CNNbuddy

Short version: **be honest, test what you touch, and never merge code you can't explain.**

## Ground rules (in order of importance)

1. **Honesty over impressiveness.** If a feature can't actually work on a user's PC, say so in the UI, the docs, and the commit message. Plausible-looking but broken output is the one unforgivable sin here. Refusals with a clear message beat silent wrong answers.
2. **Local-first, always.** No telemetry, no accounts, no silent network calls, no cloud dependencies. The only network access the app needs is the user's own browser → localhost.
3. **Tests are the receipt.** Run the suite before every push:
   ```bash
   python3 -m compileall -q backend scripts && python -m pytest backend/tests -q
   python3 scripts/check_simulators.py
   cd frontend && npm run check:quick-export && npm run check:file-safety && npm run check:agent-tools && npm run build
   ```
4. **Keep the offline path working.** Demo mode (no backend) must always render the UI. `FALLBACK_*` in `frontend/src/lib/content.ts` mirrors the backend's content — edit both in the same commit.
5. **Branch discipline.** Work on your branch; open a PR; merge with a real description. `main` is protected by review, not luck.
6. **Argue feature decisions, don't assert them.** `python3 scripts/advisors.py` runs a scripted panel of six advisors over a proposed feature and prints a verdict where every line is labelled **measured** (a number computed from this repo at run time), **cited** (a file and line, with the exact words that line must still contain) or **reasoned** (an argument, which may be wrong). It is not an AI and does not pretend to be. Before proposing a big feature, run the panel on it; if a citation drifts, `--check-citations` fails and `backend/tests/test_advisors.py` fails CI with it.

## Style notes

- Frontend: TypeScript strict; functional components; the cream/walnut palette lives in `frontend/src/index.css` variables. Big vendor chunks are fine — split deliberately with `manualChunks`.
- Backend: FastAPI; every long operation streams NDJSON (newline-delimited JSON) so the UI can show progress; training is guarded by a one-at-a-time lock (`app/train.py`).
- Comments: say **why**, not what. Every non-obvious decision in this repo has a reason written next to it — keep it that way.
- Errors users see should be sentences a beginner can act on ("port 8000 is already in use — close the other window and try again"), not stack traces.

## Commit messages

Subject line: what shipped, scope in parens when versioned (e.g. `(v1.8.0)`). Body: the *why*, the honest caveats, and exactly what was verified vs. not verified.
