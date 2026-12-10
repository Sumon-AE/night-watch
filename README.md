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
  Compilation runs in the background so `SESSION_START` / `RULES_UPDATE` are acknowledged at once.

## Run locally
```
pip install -r requirements.txt
set GEMINI_API_KEY=your_key        (Windows)   |   export GEMINI_API_KEY=your_key   (Linux/macOS)
python -m uvicorn main:app --reload
```

## Deploy (Render)
Build: `pip install -r requirements.txt` · Start: `uvicorn main:app --host 0.0.0.0 --port $PORT` ·
Environment variable: `GEMINI_API_KEY` (never committed).

## Tech stack
Python, FastAPI, Uvicorn, Google Gemini API (rule-text translation). State is kept in memory.

## AI usage / credits
- AI coding assistant: **Claude (Anthropic)** — helped design and write the code and tests.
- Runtime AI: **Google Gemini API** — translates the English rule texts.
- Team SA: Md. Rakibul Hasan Sumon (lead), Mst. Ariba Khanam Ety — BUET.
