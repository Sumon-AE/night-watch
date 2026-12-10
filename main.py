"""Night Watch: real-time rule engine API for Byte City Bank (RUET CSE Fest 2K27, Mission 01)."""
import asyncio
import json
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import compiler
from engine import (MONEY, MONEY_IN, MONEY_OUT, BadEvent, Ledger, ack, fingerprint, parse_ts, tsec,
                    validate_envelope, validate_fields)

@asynccontextmanager
async def lifespan(app):
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=64))
    yield


app = FastAPI(title="Night Watch", lifespan=lifespan)
SESSIONS = {}
RESPONSE_BUDGET = 7.0


class Pending:
    def __init__(self, ev, fp, arrival):
        self.ev = ev
        self.fp = fp
        self.arrival = arrival
        self.future = asyncio.get_running_loop().create_future()
        self.handle = None


class Session:
    def __init__(self, ev):
        cfg = ev["config"]
        self.ledger = Ledger(cfg)
        self.gap = max(0, cfg["gap_timeout_ms"]) / 1000.0
        self.responses = {}
        self.buffer = {}
        self.next_seq = ev["seq"] + 1
        self.live = compiler.RulesetHandle(cfg["rules"])
        self.wake = asyncio.Event()
        self.pumping = False


def error(code, status=400):
    return JSONResponse({"error": code}, status_code=status)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request):
    loop = asyncio.get_running_loop()
    arrival = loop.time()
    raw = await request.body()
    try:
        ev = json.loads(raw)
    except Exception:
        return error("MALFORMED_JSON")
    if not isinstance(ev, dict):
        return error("MALFORMED_JSON")
    try:
        validate_envelope(ev)
        sess = SESSIONS.get(ev["session_id"])
        if sess is None and ev["type"] != "SESSION_START":
            raise BadEvent("UNKNOWN_SESSION")
        validate_fields(ev)
        if sess is not None and ev["type"] in MONEY:
            accounts = sess.ledger.balances
            if ev["account_id"] not in accounts:
                raise BadEvent("UNKNOWN_ACCOUNT")
            if (ev["type"] == "TRANSFER" and ev["rail"] == "INTERNAL"
                    and ev["counterparty"]["account_id"] not in accounts):
                raise BadEvent("UNKNOWN_ACCOUNT")
    except BadEvent as e:
        return error(e.code, e.status)

    seq = ev["seq"]
    fp = fingerprint(ev)
    if sess is None:
        sess = Session(ev)
        SESSIONS[ev["session_id"]] = sess
        body = ack()
        sess.responses[seq] = (200, body, fp)
        sess.ledger.history.append((tsec(parse_ts(ev["ts"])), ev))
        sess.ledger.events[seq] = ev
        return JSONResponse(body)

    if seq in sess.responses:
        status, body, old_fp = sess.responses[seq]
        if old_fp != fp:
            return error("PAYLOAD_MISMATCH", 409)
        return JSONResponse(body, status_code=status)
    if seq in sess.buffer:
        pend = sess.buffer[seq]
        if pend.fp != fp:
            return error("PAYLOAD_MISMATCH", 409)
        status, body = await asyncio.shield(pend.future)
        return JSONResponse(body, status_code=status)
    if seq < sess.next_seq:
        return error("STALE_SEQ", 409)

    pend = Pending(ev, fp, arrival)
    if ev["type"] == "RULES_UPDATE":
        pend.handle = compiler.RulesetHandle(ev["rules"])
    sess.buffer[seq] = pend
    sess.wake.set()
    if not sess.pumping:
        sess.pumping = True
        asyncio.ensure_future(pump(sess))
    status, body = await asyncio.shield(pend.future)
    return JSONResponse(body, status_code=status)


async def pump(sess):
    """Processes the night strictly in seq order; gives up a missing seq after the gap timeout."""
    loop = asyncio.get_running_loop()
    try:
        while True:
            if sess.next_seq in sess.buffer:
                pend = sess.buffer[sess.next_seq]
                seq = sess.next_seq
                try:
                    status, body = await process(sess, pend)
                except Exception:
                    traceback.print_exc()
                    status, body = 200, ack()
                sess.responses[seq] = (status, body, pend.fp)
                del sess.buffer[seq]
                sess.next_seq = seq + 1
                if not pend.future.done():
                    pend.future.set_result((status, body))
                continue
            if not sess.buffer:
                break
            deadline = min(p.arrival for p in sess.buffer.values()) + sess.gap
            now = loop.time()
            if now >= deadline:
                sess.next_seq = min(sess.buffer)
                continue
            sess.wake.clear()
            try:
                await asyncio.wait_for(sess.wake.wait(), timeout=deadline - now)
            except asyncio.TimeoutError:
                pass
    finally:
        sess.pumping = False
        if sess.buffer:
            sess.pumping = True
            asyncio.ensure_future(pump(sess))


async def process(sess, pend):
    ev = pend.ev
    typ = ev["type"]
    ledger = sess.ledger
    dt = parse_ts(ev["ts"])
    cur_t = tsec(dt)
    if typ in MONEY_IN:
        body = ledger.money_in(ev)
    elif typ in MONEY_OUT:
        acct = ev["account_id"]
        needs_rules = acct not in ledger.frozen and ledger.balances[acct] >= ev["amount"]
        if needs_rules and sess.live is not None:
            budget = RESPONSE_BUDGET - (asyncio.get_running_loop().time() - pend.arrival)
            await sess.live.wait(budget)
        body = ledger.money_out(ev, ev["seq"], cur_t, dt, sess.live)
    else:
        if typ == "RULES_UPDATE" and pend.handle is not None:
            sess.live = pend.handle
        elif typ == "ANALYST_VERDICT":
            ledger.verdict(ev)
        body = ack()
    ledger.history.append((cur_t, ev))
    ledger.events[ev["seq"]] = ev
    return 200, body


@app.get("/debug/stats")
def stats():
    return {"sessions": len(SESSIONS), "cached_rules": len(compiler.CACHE), "llm": compiler.STATS,
            "models": compiler.MODEL_STATE}
