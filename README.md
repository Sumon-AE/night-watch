# Night Watch — Team SA

Real-time fraud rule engine API for **Byte City – AI Hackathon, RUET CSE Fest 2K27 (Mission 01)**.

## Endpoints
- `GET /health` → `{"status":"ok"}`
- `POST /decide` → one night event in, one decision out (`APPROVE` / `HOLD` / `DECLINE` / `ACK`, or an error).

## How it works
- **main.py** – HTTP layer. Keeps one isolated state per `session_id`, puts every night back in `seq` order
  (waits `gap_timeout_ms` for a missing event, then gives it up), answers duplicates with the stored response,
  and returns `PAYLOAD_MISMATCH` / `STALE_SEQ` when needed.
- **engine.py** – request validation (400 error codes), the bank ledger (balances, holds, hold capacity per hour,
  analyst verdicts, freezes, internal transfers), all built-in facts and history features of the keyword table,
  and the rule evaluator (strict types, missing facts, priority order, stop flag).
- **compiler.py** – turns each rule's spoken English text into the exact rule language. An LLM (Google Gemini API)
  translates the condition using the full keyword table and the desk's conventions; the outcome
  (decision, reason, freeze, stop) is read deterministically from the fixed outcome words; numbers and quoted values
  are cross-checked against the text and the LLM is asked again if they don't match. Results are cached per text.
  Compilation runs in the background so `SESSION_START` / `RULES_UPDATE` are acknowledged at once; a money event
  waits for its ruleset at most ~7 s. Large rulesets are split into chunks compiled in parallel. Two Gemini models
  are asked at once (on different API keys); if they are slow or overloaded (HTTP 503), other model families are
  raced in, and after an overload the service asks four models at once for 90 s. Groq (optional) is a last-resort
  backup from a different provider. The first valid answer wins.

## Testing
- The Night 0 practice set is replayed against the service (all 7 responses match exactly).
- 120+ extra cases: validation errors, duplicates, payload mismatch, out-of-order and dropped events, stale copies,
  30 concurrent requests on one account, holds and hourly hold capacity, analyst verdicts, freezes, internal
  transfers, history features, a mid-night rules update, and several nights at once.
- Read-only monitoring helper (not used by the grader): `GET /debug/stats`.

## Run locally
```
pip install -r requirements.txt
set GEMINI_API_KEY=your_key        (Windows)   |   export GEMINI_API_KEY=your_key   (Linux/macOS)
python -m uvicorn main:app --reload
```

## Deploy (Render)
Build: `pip install -r requirements.txt` · Start: `uvicorn main:app --host 0.0.0.0 --port $PORT` ·
Environment variables: `GEMINI_API_KEY` (optional: `GEMINI_API_KEYS` for extra keys, `GROQ_API_KEY` for the backup provider) — never committed.

## Tech stack
Python, FastAPI, Uvicorn, Google Gemini API (rule-text translation). State is kept in memory.

## AI tools used
- AI coding assistant: **Claude (Anthropic)** — helped design and write the code and tests.
- Runtime AI: **Google Gemini API** (Flash-Lite and Flash models) — translates the English rule texts;
  **Groq** (Llama 3.3 70B) as an optional backup.

## Credits
- [FastAPI](https://fastapi.tiangolo.com/) (MIT License) and [Uvicorn](https://www.uvicorn.org/) (BSD License).
- Python standard library only otherwise; hosted on Render.
- Team SA: Md. Rakibul Hasan Sumon (lead), Mst. Ariba Khanam Ety — BUET.
