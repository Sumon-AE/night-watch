"""Turns the desk's English rule texts into compiled rules, using an LLM plus deterministic checks."""
import asyncio
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from engine import BUILTINS, ENUMS, EVENT_FIELDS, FEATURES

OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
OP_ALIASES = {"==": "eq", "=": "eq", "equals": "eq", "!=": "neq", "not_equals": "neq", ">": "gt",
              ">=": "gte", "<": "lt", "<=": "lte", "contains": "contains_any", "missing": "is_missing",
              "not in": "not_in", "notin": "not_in", "nin": "not_in"}
DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
REASONS = {"ACCOUNT_TAKEOVER", "MULE_ACTIVITY", "SOCIAL_ENGINEERING_SCAM", "CARD_TESTING",
           "DORMANT_REACTIVATION", "NONE"}
EVENT_TYPE_CODES = {"LOGIN", "DEVICE_CHANGE", "SIM_SWAP", "PASSWORD_RESET", "BENEFICIARY_ADD", "TRANSFER",
                    "MFS_CASHOUT", "CARD_TXN", "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN", "ANALYST_VERDICT",
                    "SESSION_START", "SESSION_END", "RULES_UPDATE"}
ENUM_STRINGS = set().union(*ENUMS.values()) | EVENT_TYPE_CODES

DEFAULT_MODELS = ("gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.6-flash,gemini-3.8-flash,gemini-2.5-flash-lite,"
                  "gemini-2.5-flash,gemini-3-flash-preview")
START_PARALLEL = 2
HEDGE_AFTER = 3.0
OVERLOAD = {"until": 0.0}
CALL_TIMEOUT = 10.0
CHUNK = 4
POOL = ThreadPoolExecutor(max_workers=64)

CACHE = {}
INFLIGHT = {}
MODEL_STATE = {}
STATS = {"calls": 0, "ok": 0, "fail": 0, "last_error": None, "last_model": None, "last_ms": None, "errors": []}


def _note_error(err):
    STATS["errors"] = (STATS["errors"] + [f"{time.strftime('%H:%M:%S')} {err}"])[-12:]
    print("[llm]", err, flush=True)

SYSTEM_PROMPT = r"""
You translate a bank risk desk's spoken English fraud rules into an exact JSON rule language.
Return ONLY JSON. Translate literally and exactly: never add, drop, merge or "fix" a condition.

# Target form of one compiled rule
{"when": CONDITION, "decision": "APPROVE"|"HOLD"|"DECLINE",
 "reason": "ACCOUNT_TAKEOVER"|"MULE_ACTIVITY"|"SOCIAL_ENGINEERING_SCAM"|"CARD_TESTING"|"DORMANT_REACTIVATION"|"NONE",
 "freeze": true|false, "stop": true|false}
CONDITION is one of:
  {"fact": KEYWORD, "op": OPERATOR, "value": VALUE}
  {"all": [CONDITION, ...]}   true when every child is true (empty list = true)
  {"any": [CONDITION, ...]}   true when at least one child is true (empty list = false)
  {"not": CONDITION}
OPERATOR: eq, neq, gt, gte, lt, lte, in, not_in, contains_any, is_missing (value null).

# How the desk speaks (these conventions are always followed)
- "X or more" / "at least X" -> gte X.  "X or less" / "no more than X" -> lte X.
  "more than X" -> gt X.  "less than X" -> lt X.
- "is" / "equals" / "is equal to" -> eq.  "is not equal to" / "is something other than" -> neq.
- "it is not the case that ..." -> {"not": ...} wrapping exactly the group it covers.
- "is missing or null" -> is_missing (value null).
- "is one of: a, b" -> in [a, b].  "is none of: a" -> not_in [a] (also for one element).
- "contains any of these, ignoring case: "x", "y"" -> contains_any ["x", "y"].
- Empty lists/groups are said with what they give: "one of an empty list of values, which is never true" -> in [];
  "none of an empty list of values, which is always true" -> not_in []; "all of an empty list of conditions are met,
  which is always true" -> {"all": []}; "any of an empty list of conditions, which is never true" -> {"any": []};
  "contains any of an empty list ..." -> contains_any [].
- Grouping: "both A and B" -> all; "either A or B" -> any; "all of these: ...", "N things come together: ...",
  "on top of both of those ..." -> all; "any one of these: ..." -> any. A plain top-level list joined by
  commas/"and" -> all. Keep the exact nesting the words give.
- Numbers are digits exactly as written (can be negative or very large). "Taka" and "minutes" are units only.
- Text in double quotes is an open-text value: copy it EXACTLY as a JSON string (case, spaces, punctuation, Bangla).
- Published enum values are said in plain words; output the exact code:
  rail: NPSB, BEFTN, RTGS, INTERNAL ("sent by RTGS" -> event.rail eq "RTGS"; "an internal transfer" -> "INTERNAL").
  segment: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL ("elderly customers" -> event.customer.segment eq "ELDERLY").
  age band: "18-25", "26-35", "36-45", "46-59", "60+" ("aged 60 or more" -> event.customer.age_band eq "60+").
  entry mode: ONLINE, POS ("made online" -> "ONLINE", "at a point of sale"/"in a shop" -> "POS").
  verdict: FRAUD, LEGIT.  event type codes: see event.type below.
- Types are strict, never convert: true/false -> JSON booleans; null -> null; "the number 1" -> 1 (a number, even
  when the fact is a boolean); "the string "7000"" -> "7000" (a string, even when the fact is a number).
- Outcome words: approve/hold/decline -> decision. "as an account takeover" -> ACCOUNT_TAKEOVER, "as mule activity"
  -> MULE_ACTIVITY, "as a social engineering scam" -> SOCIAL_ENGINEERING_SCAM, "as card testing" -> CARD_TESTING,
  "as a dormant reactivation" -> DORMANT_REACTIVATION, "with no fraud reason" -> NONE. "freeze the account" ->
  freeze true (otherwise false). "don't check any further rules" -> stop true; "keep checking the rest" -> stop false.
- Reason words or memo words may hint at a purpose: ignore that, the text decides.

# Keyword table: the ONLY fact names that exist. Pick the one whose meaning matches EXACTLY:
# same event kinds, same key (account / customer / card / device / payee), same filter, same window N,
# and whether the current event also counts. If nothing matches exactly (a window N that is not listed,
# a different set of event kinds, a "not counting this one" variant that does not exist, a risk score,
# anything else not defined), use the fact name "undefined" (it always reads as missing). Never approximate.

## Fields of the current event (only these paths)
event.type: LOGIN (login), DEVICE_CHANGE (device change), SIM_SWAP (SIM swap), PASSWORD_RESET (password reset),
  BENEFICIARY_ADD (beneficiary add / saved a new payee), TRANSFER (transfer), MFS_CASHOUT (MFS cash-out),
  CARD_TXN (card payment), BILL_PAY (bill payment), SALARY_CREDIT (salary credit), REMITTANCE_IN (incoming
  remittance), ANALYST_VERDICT (analyst verdict)
event.amount (amount in Taka), event.account_id (customer's own account), event.customer.id,
event.customer.segment, event.customer.age_band, event.customer.account_age_days (days since the account was opened),
event.customer.last_active_days (days since the customer was last active before tonight),
event.customer.avg_monthly_out (customer's average monthly outgoing amount), event.customer.home_geo (customer's
usual city or district), event.geo (where this event was made), event.device_id (device used), event.rail,
event.memo (free text the customer wrote), event.counterparty.account_id (payee's account),
event.counterparty.bank (payee's bank), event.counterparty.name (payee's name), event.counterparty.first_seen (date
first paid this payee), event.agent_id (MFS agent), event.card_id, event.merchant.id, event.merchant.category (what
the merchant sells), event.merchant.country, event.entry_mode, event.biller_category (kind of bill),
event.source (who paid the salary), event.source_country (where the remittance came from), event.success (whether
the login worked), event.old_device_id, event.new_device_id, event.method (how the password was reset),
event.beneficiary.account_id, event.beneficiary.bank, event.beneficiary.name, event.ref_seq, event.verdict

## Built-in facts
account.balance: what the customer could still spend from the account just before this event (available balance)
txn.hour: the hour (0-23) a Dhaka clock showed when the event happened
txn.geo_is_home: boolean, the event's place is exactly the customer's usual city/district
txn.amount_pct_of_monthly_avg: the amount as a whole percentage of the customer's average monthly outgoing amount
counterparty.is_new: boolean, this is a transfer to a payee this customer has never paid before
counterparty.first_seen_days: how many days ago (Dhaka calendar) the customer first paid this payee
counterparty.confirmed_fraud: boolean, the bank's analysts have confirmed this payee as a fraudster
counterparty.mins_since_beneficiary_add: full minutes since this customer last added this payee as a beneficiary

## Features (tonight's history). OUT4 = outgoing payments = transfers, MFS cash-outs, card payments, bill payments.
## "N min" = in the N minutes before this event. "+cur" = the current event also counts. Otherwise only earlier events.
f.agents_90m: number of different MFS agents among MFS cash-outs from the same account, 90 min, +cur
f.bills_20m: number of bill payments from the same account, 20 min
f.card_cnt_5m: number of card payments with the same card, 5 min
f.card_count_10m: number of card payments with the same card, 10 min
f.card_txn_15m: number of card payments with the same card, 15 min
f.card_30m: number of card payments with the same card, 30 min
f.small_card_10m: number of card payments with the same card whose amount is at most 100, 10 min
f.card_max_30m: largest amount among card payments with the same card, 30 min
f.card_max_120m: largest amount among card payments with the same card, 120 min, +cur
f.cashouts_10m: number of MFS cash-outs from the same account, 10 min
f.cash_count_60m: number of MFS cash-outs by the same customer, 60 min
f.cash_max_45m: largest amount among MFS cash-outs from the same account, 45 min
f.cp_senders_30m: number of different sending accounts among transfers to the same payee account, 30 min, +cur
f.senders_15m: number of different sending accounts among transfers to the same payee account, 15 min, +cur
f.senders_to_cp_60m: number of different sending accounts among transfers to the same payee account, 60 min, +cur
f.payers_60m: number of different sending accounts among transfers to the same payee account, 60 min (current NOT counted)
f.cust_amt_60m: total amount of transfers or logins of the same customer, 60 min
f.dev_big_60m: number of transfers or MFS cash-outs from the same device with amount at least 10000, 60 min
f.dev_fail_30m: number of failed logins on the same device, 30 min
f.dev_people_60m: number of different customers among logins or transfers on the same device, 60 min
f.devices_60m: number of different devices among logins of the same customer, 60 min
f.failed_25m: number of failed logins of the same customer, 25 min
f.failed_logins_20m / f.failed_logins_30m / f.failed_logins_45m / f.failed_logins_60m: number of failed logins of the
  same customer in 20 / 30 / 45 / 60 min (no other window exists)
f.out_count_10m / _15m / _20m / _25m / _30m (written f.out_count_10m etc.): number of OUT4 from the same account in
  10 / 15 / 20 / 25 / 30 min
f.out_cnt_60m: number of OUT4 from the same account, 60 min
f.out_sum_15m / f.out_sum_30m / f.out_sum_60m / f.out_sum_90m: total amount of OUT4 from the same account, N min
f.out_sum_30m_inc: total amount of OUT4 from the same account, 30 min, +cur
f.out_new_sum_90m: total amount of transfers from the same account to payees never paid before, 90 min
f.tr_max_60m: largest amount among transfers from the same account, 60 min
f.last_memo: memo of the latest earlier transfer from the same account
f.last_out_memo: memo of the latest earlier transfer or MFS cash-out from the same account
f.last_reset_method: method of the latest earlier password reset of the same customer
f.new_device: the new device of the latest earlier device change of the same customer
f.mins_since_device_change: minutes since the latest device change of the same customer
f.mins_since_fail: minutes since the latest failed login of the same customer
f.mins_since_login: minutes since the latest successful login of the same customer
f.mins_since_out: minutes since the latest OUT4 from the same account
f.mins_since_reset: minutes since the latest password reset of the same customer
f.mins_since_sim_swap: minutes since the latest SIM swap of the same customer

Notes: "the SIM was swapped 60 minutes ago or less" -> f.mins_since_sim_swap lte 60. "it's a transfer to a payee they
have never paid before" -> counterparty.is_new eq true (this one fact already means a transfer to a new payee: do not
add event.type). "the amount is 50000 Taka or more" -> event.amount gte 50000. "it's a card payment" -> event.type eq
"CARD_TXN". Outgoing payments are always said with their four kinds; another list of kinds means another fact.

# Examples
Text: "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."
Output: {"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true,"stop":true}

Text: "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."
Output: {"when":{"all":[{"fact":"f.failed_logins_45m","op":"gte","value":2},{"fact":"f.mins_since_sim_swap","op":"lte","value":60}]},"decision":"HOLD","reason":"ACCOUNT_TAKEOVER","freeze":false,"stop":false}

Text: "Approve it with no fraud reason and keep checking the rest when it is not the case that both the payee's bank is one of these: "City Bank", "Eastern Bank" and the memo contains any of these, ignoring case: "gift", "lottery"."
Output: {"when":{"not":{"all":[{"fact":"event.counterparty.bank","op":"in","value":["City Bank","Eastern Bank"]},{"fact":"event.memo","op":"contains_any","value":["gift","lottery"]}]}},"decision":"APPROVE","reason":"NONE","freeze":false,"stop":false}
""".strip()


def _strip_quotes(text):
    return re.sub(r'"[^"]*"|“[^”]*”', " ", text)


def quoted_values(text):
    out = []
    for m in re.finditer(r'"([^"]*)"|“([^”]*)”', text):
        out.append(m.group(1) if m.group(1) is not None else m.group(2))
    return out


def parse_outcome(text):
    """Reads decision, reason, freeze and stop straight from the fixed outcome words."""
    t = _strip_quotes(text).lower().replace("’", "'")
    res = {}
    dec = set()
    for m in re.finditer(r"\b(approv\w*|declin\w*|hold|holds|holding|held)\s+(it|this|the payment|the transaction)\b", t):
        w = m.group(1)
        dec.add("APPROVE" if w.startswith("approv") else "DECLINE" if w.startswith("declin") else "HOLD")
    if len(dec) != 1:
        dec = set()
        for m in re.finditer(r"\b(approv\w*|declin\w*|hold|holds|holding|held)\b", t):
            w = m.group(1)
            dec.add("APPROVE" if w.startswith("approv") else "DECLINE" if w.startswith("declin") else "HOLD")
    if len(dec) == 1:
        res["decision"] = dec.pop()
    reasons = set()
    for phrase, code in (("account takeover", "ACCOUNT_TAKEOVER"), ("mule activity", "MULE_ACTIVITY"),
                         ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"), ("card testing", "CARD_TESTING"),
                         ("dormant reactivation", "DORMANT_REACTIVATION"), ("no fraud reason", "NONE")):
        if phrase in t:
            reasons.add(code)
    if len(reasons) == 1:
        res["reason"] = reasons.pop()
    res["freeze"] = bool(re.search(r"\bfreez\w*\s+(the|this|that|their|its)\s+account", t))
    if re.search(r"further rules|any more rules|no more rules|(n't|not|no)\s+(check\w*\s+)?(any\s+)?other rules", t):
        res["stop"] = True
    elif re.search(r"\bkeep\w*\s+check\w*|\bthe rest\b|\bcontinue\w*\s+(check|evaluat)\w*", t):
        res["stop"] = False
    return res


def _num(v):
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def normalize_cond(c, depth=0):
    if depth > 12 or not isinstance(c, dict):
        raise ValueError("bad condition")
    for key in ("all", "any"):
        if key in c:
            kids = c[key]
            if not isinstance(kids, list):
                raise ValueError("bad group")
            return {key: [normalize_cond(k, depth + 1) for k in kids]}
    if "not" in c:
        return {"not": normalize_cond(c["not"], depth + 1)}
    fact = c.get("fact")
    op = c.get("op")
    if not isinstance(fact, str) or not isinstance(op, str):
        raise ValueError("bad leaf")
    fact = fact.strip()
    op = op.strip().lower()
    op = OP_ALIASES.get(op, op)
    if op not in OPS:
        raise ValueError("bad op " + op)
    if fact.startswith("event.") and fact[6:] in BUILTINS:
        fact = fact[6:]
    value = c.get("value")
    if isinstance(value, list):
        value = [_num(x) for x in value]
    else:
        value = _num(value)
    if op in ("in", "not_in", "contains_any") and not isinstance(value, list):
        value = [value]
    if op == "is_missing":
        value = None
    return {"fact": fact, "op": op, "value": value}


def _walk(c, leaves):
    if "all" in c or "any" in c:
        for k in c.get("all", c.get("any")):
            _walk(k, leaves)
    elif "not" in c:
        _walk(c["not"], leaves)
    else:
        leaves.append(c)


def check_against_text(text, when):
    """Light sanity checks: numbers and quoted strings of the text must be used. Returns a list of problems."""
    problems = []
    leaves = []
    _walk(when, leaves)
    known = EVENT_FIELDS | BUILTINS | set(FEATURES) | {"undefined"}
    used_nums = set()
    used_strs = set()
    for leaf in leaves:
        f = leaf["fact"]
        if f not in known and not re.match(r"^f\.[a-z_]+_\d+m(_inc)?$", f) and not f.startswith("undefined"):
            problems.append(f"unknown fact name {f}")
        m = re.search(r"_(\d+)m(_inc)?$", f)
        if m:
            used_nums.add(int(m.group(1)))
        vals = leaf["value"] if isinstance(leaf["value"], list) else [leaf["value"]]
        for v in vals:
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, int):
                used_nums.add(v)
            elif isinstance(v, str):
                used_strs.add(v)
                for d in re.findall(r"\d+", v):
                    used_nums.add(int(d))
    plain = _strip_quotes(text)
    text_nums = {int(x) for x in re.findall(r"(?<![\w.])-?\d+(?![\w])", plain.replace(",", ""))}
    if any(leaf["fact"].startswith("undefined") for leaf in leaves):
        text_nums = set()
    for n in text_nums:
        if n not in used_nums and abs(n) not in used_nums:
            problems.append(f"number {n} from the text is not used")
    for q in quoted_values(text):
        if q not in used_strs:
            problems.append(f'quoted value "{q}" from the text is not used exactly')
    for s in used_strs:
        if s not in quoted_values(text) and s not in ENUM_STRINGS:
            problems.append(f'string value "{s}" is neither quoted in the text nor an enum code')
    return problems


def build_rule(text, raw):
    if not isinstance(raw, dict):
        raise ValueError("not an object")
    when = normalize_cond(raw.get("when"))
    out = parse_outcome(text)
    decision = out.get("decision") or str(raw.get("decision", "")).upper()
    reason = out.get("reason") or str(raw.get("reason", "")).upper()
    if decision not in DECISIONS:
        raise ValueError("bad decision")
    if reason not in REASONS:
        reason = "NONE"
    freeze = out["freeze"] or (raw.get("freeze") is True and "frozen" in text.lower())
    stop = out["stop"] if "stop" in out else raw.get("stop") is True
    return {"when": when, "decision": decision, "reason": reason, "freeze": bool(freeze and decision == "DECLINE"),
            "stop": bool(stop)}


def _http_post(url, headers, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")
        except Exception:
            detail = ""
        return e.code, detail
    except Exception as e:
        return 0, str(e)


THINKING_OPTIONS = [{"thinkingLevel": "minimal"}, {"thinkingLevel": "low"}, {"thinkingBudget": 0}, None]


def _state(key, model):
    return MODEL_STATE.setdefault(f"{model}#{key[-4:]}", {"dead": False, "cool": 0.0, "think": None})


def _gemini_call(key, model, user_text, timeout):
    state = _state(key, model)
    if state["dead"] or time.time() < state["cool"]:
        return None, "skipped"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    options = [state["think"]] if state["think"] is not None else THINKING_OPTIONS
    last = "no attempt"
    for think in options:
        gen = {"temperature": 0, "responseMimeType": "application/json", "maxOutputTokens": 8192}
        if think and think != "none":
            gen["thinkingConfig"] = think
        body = {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                "generationConfig": gen}
        status, text = _http_post(url, headers, body, timeout)
        if status == 200:
            state["think"] = think or "none"
            try:
                data = json.loads(text)
                parts = data["candidates"][0]["content"]["parts"]
                out = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                return out, None
            except Exception as e:
                return None, f"bad response {e}"
        last = f"{model} HTTP {status}: {text[:200]}"
        if status == 0 or status >= 500:
            OVERLOAD["until"] = time.time() + 90
        if status == 400 and think is not None:
            continue
        if status == 404:
            state["dead"] = True
        elif status == 429:
            state["cool"] = time.time() + 20
        elif status in (401, 403):
            state["cool"] = time.time() + 60
        break
    return None, last


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODELS = "llama-3.3-70b-versatile,openai/gpt-oss-120b"


def _groq_call(model, user_text, timeout):
    key = os.environ.get("GROQ_API_KEY", "").strip()
    state = _state("groq", model)
    if not key or state["dead"] or time.time() < state["cool"]:
        return None, "skipped"
    body = {"model": model, "temperature": 0, "max_tokens": 4096, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]}
    status, text = _http_post(GROQ_URL, {"Content-Type": "application/json", "Authorization": "Bearer " + key},
                              body, timeout)
    if status == 200:
        try:
            return json.loads(text)["choices"][0]["message"]["content"], None
        except Exception as e:
            return None, f"groq {model} bad response {e}"
    if status == 404:
        state["dead"] = True
    elif status in (401, 403, 413, 429):
        state["cool"] = time.time() + 30
    return None, f"groq {model} HTTP {status}: {text[:200]}"


def _openai_call(user_text, timeout):
    base = os.environ.get("OPENAI_COMPAT_BASE_URL", "").rstrip("/")
    key = os.environ.get("OPENAI_COMPAT_API_KEY", "")
    model = os.environ.get("OPENAI_COMPAT_MODEL", "")
    if not (base and key and model):
        return None, "not configured"
    body = {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]}
    status, text = _http_post(base + "/chat/completions",
                              {"Content-Type": "application/json", "Authorization": "Bearer " + key}, body, timeout)
    if status != 200:
        return None, f"openai-compat HTTP {status}: {text[:200]}"
    try:
        return json.loads(text)["choices"][0]["message"]["content"], None
    except Exception as e:
        return None, f"bad response {e}"


def _keys():
    raw = os.environ.get("GEMINI_API_KEY", "") + "," + os.environ.get("GEMINI_API_KEYS", "")
    return list(dict.fromkeys(k.strip() for k in re.split(r"[,\s]+", raw) if k.strip()))


def _attempt(key, model, user_text):
    STATS["calls"] += 1
    if key == "groq":
        out, err = _groq_call(model, user_text, CALL_TIMEOUT)
        return "groq:" + model, out, err
    out, err = _gemini_call(key, model, user_text, CALL_TIMEOUT)
    return model, out, err


def _plan(models, keys):
    """Attempt order: first-choice models on different keys, then the next model family, then the rest."""
    groups = [models[i:i + 2] for i in range(0, len(models), 2)]
    plan = []

    def add(key, model):
        if (key, model) not in plan:
            plan.append((key, model))

    for shift in range(len(keys)):
        for group in groups[:2]:
            for j, model in enumerate(group):
                add(keys[(j + shift) % len(keys)], model)
    for group in groups[2:]:
        for key in keys:
            for model in group:
                add(key, model)
    return plan + plan[:2]


def llm_raw(user_text):
    """Blocking. Asks two models at once, adds another one every 2 s and after every failure. First answer wins."""
    models = [m.strip() for m in os.environ.get("GEMINI_MODELS", DEFAULT_MODELS).split(",") if m.strip()]
    plan = _plan(models, _keys())
    if os.environ.get("GROQ_API_KEY", "").strip():
        groq = [("groq", m.strip()) for m in os.environ.get("GROQ_MODELS", DEFAULT_GROQ_MODELS).split(",") if m.strip()]
        plan = plan[:4] + groq[:1] + plan[4:] + groq[1:]
    order = iter(plan)
    pending = set()

    def launch():
        for key, model in order:
            st = _state(key, model)
            if st["dead"] or time.time() < st["cool"]:
                continue
            pending.add(POOL.submit(_attempt, key, model, user_text))
            return True
        return False

    overloaded = time.time() < OVERLOAD["until"]
    for _ in range(4 if overloaded else START_PARALLEL):
        launch()
    hedge = 1.5 if overloaded else HEDGE_AFTER
    end = time.time() + 25
    while pending and time.time() < end:
        done, _ = wait(pending, timeout=hedge, return_when=FIRST_COMPLETED)
        if not done:
            launch()
            continue
        for f in done:
            pending.discard(f)
            try:
                model, out, err = f.result()
            except Exception as e:
                model, out, err = "?", None, repr(e)
            if out:
                return out, model
            if err and err != "skipped":
                _note_error(err)
            launch()
    out, err = _openai_call(user_text, CALL_TIMEOUT)
    if out:
        return out, "openai-compat"
    if err != "not configured":
        _note_error(err)
    STATS["last_error"] = STATS["errors"][-3:] or "no LLM key configured"
    return None, None


def _loads(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(json)?", "", text).rstrip("`").strip()
    return json.loads(text)


def _ask(texts, feedback=None):
    lines = ["Translate each rule text. Return JSON exactly like",
             '{"rules": [{"key": "r1", "when": {...}, "decision": "...", "reason": "...", "freeze": false, "stop": false}]}',
             "with one entry per key.", ""]
    for i, t in enumerate(texts, 1):
        lines.append(f"r{i}: {t}")
        if feedback and feedback.get(i):
            lines.append(f"   (a previous translation of r{i} was wrong: {feedback[i]}. Re-read the text carefully.)")
    start = time.time()
    raw, model = llm_raw("\n".join(lines))
    STATS["last_ms"] = int((time.time() - start) * 1000)
    STATS["last_model"] = model
    if raw is None:
        return {}
    try:
        data = _loads(raw)
    except Exception:
        return {}
    items = data.get("rules") if isinstance(data, dict) else data
    if isinstance(items, dict):
        items = [dict(v, key=k) for k, v in items.items() if isinstance(v, dict)]
    if isinstance(data, dict) and "when" in data and len(texts) == 1:
        items = [dict(data, key="r1")]
    result = {}
    for item in items or []:
        if not isinstance(item, dict):
            continue
        m = re.match(r"r?(\d+)$", str(item.get("key", "")).strip())
        if m and 1 <= int(m.group(1)) <= len(texts):
            result[int(m.group(1))] = item
    return result


def compile_batch_blocking(texts):
    """Compiles a list of texts. Returns {text: compiled rule}. Retries once with feedback when checks fail."""
    out = {}
    answers = _ask(texts)
    retry, feedback, first = [], {}, {}
    for i, t in enumerate(texts, 1):
        try:
            rule = build_rule(t, answers.get(i))
            problems = check_against_text(t, rule["when"])
        except Exception as e:
            rule, problems = None, [str(e)]
        if rule is not None and not problems:
            out[t] = rule
        else:
            if rule is not None:
                first[t] = rule
            retry.append(t)
            feedback[len(retry)] = "; ".join(problems)[:300]
    if retry:
        answers = _ask(retry, feedback)
        for i, t in enumerate(retry, 1):
            try:
                rule = build_rule(t, answers.get(i))
                problems = check_against_text(t, rule["when"])
            except Exception:
                rule, problems = None, ["failed"]
            if rule is not None and (not problems or t not in first):
                out[t] = rule
            elif t in first:
                out[t] = first[t]
    if out:
        STATS["ok"] += 1
    else:
        STATS["fail"] += 1
    return out


async def compile_texts(texts):
    """Async: returns {text: compiled rule}, using the cache and sharing in-flight work."""
    result = {}
    todo, waits = [], []
    for t in dict.fromkeys(texts):
        if t in CACHE:
            result[t] = CACHE[t]
        elif t in INFLIGHT:
            waits.append((t, INFLIGHT[t]))
        else:
            todo.append(t)
    if todo:
        chunks = [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
        futs = []
        for chunk in chunks:
            fut = asyncio.ensure_future(asyncio.to_thread(compile_batch_blocking, chunk))
            futs.append(fut)
            for t in chunk:
                INFLIGHT[t] = fut
        start = time.time()
        results = await asyncio.gather(*futs, return_exceptions=True)
        for chunk, done in zip(chunks, results):
            for t in chunk:
                INFLIGHT.pop(t, None)
            if isinstance(done, Exception):
                print("[compile] error", repr(done), flush=True)
                continue
            for t, rule in done.items():
                CACHE[t] = rule
                result[t] = rule
        print(f"[compile] {sum(t in result for t in todo)}/{len(todo)} rules in {int((time.time() - start) * 1000)} ms "
              f"({len(chunks)} call(s), last model {STATS['last_model']})", flush=True)
    for t, fut in waits:
        try:
            done = await asyncio.shield(fut)
        except Exception:
            done = {}
        if t in done:
            result[t] = done[t]
    return result


class RulesetHandle:
    """One ruleset (from SESSION_START or RULES_UPDATE) and its compilation."""

    def __init__(self, ruleset):
        ruleset = ruleset if isinstance(ruleset, dict) else {}
        default = ruleset.get("default")
        self.default = default if isinstance(default, dict) else {"decision": "APPROVE", "reason": "NONE"}
        rules = [r for r in (ruleset.get("rules") or []) if isinstance(r, dict)]
        rules.sort(key=lambda r: (r.get("priority") if type(r.get("priority")) is int else 0, str(r.get("id", ""))))
        self.enabled = [r for r in rules if r.get("enabled") is True and isinstance(r.get("text"), str)]
        self.compiled = {}
        self.done = asyncio.Event()
        self.task = asyncio.ensure_future(self._run())

    async def _run(self):
        try:
            results = await compile_texts([r["text"] for r in self.enabled])
            for r in self.enabled:
                rule = results.get(r["text"])
                if rule is not None:
                    self.compiled[str(r.get("id"))] = rule
        except Exception as e:
            print("[ruleset] error", repr(e), flush=True)
        finally:
            self.done.set()

    async def wait(self, timeout):
        if self.done.is_set():
            return
        try:
            await asyncio.wait_for(asyncio.shield(self.done.wait()), timeout=max(0.05, timeout))
        except asyncio.TimeoutError:
            pass

    def ready_rules(self):
        out = []
        for r in self.enabled:
            rid = str(r.get("id"))
            c = self.compiled.get(rid)
            if c is not None:
                out.append(dict(c, id=rid))
        return out
