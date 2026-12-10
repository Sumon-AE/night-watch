"""Night Watch engine: validation, bank ledger, features and rule evaluation."""
import json
import re
import unicodedata
from datetime import datetime

TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
EPOCH = datetime(1970, 1, 1)

MONEY_IN = {"SALARY_CREDIT", "REMITTANCE_IN"}
MONEY_OUT = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
MONEY = MONEY_IN | MONEY_OUT
OUT4 = ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY")

ENUMS = {
    "segment": {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"},
    "age_band": {"18-25", "26-35", "36-45", "46-59", "60+"},
    "rail": {"NPSB", "BEFTN", "RTGS", "INTERNAL"},
    "entry_mode": {"ONLINE", "POS"},
    "verdict": {"FRAUD", "LEGIT"},
}

BLOCKS = {
    "customer": {"id": "str", "segment": "segment", "age_band": "age_band",
                 "account_age_days": "count", "last_active_days": "count",
                 "avg_monthly_out": "count", "home_geo": "str"},
    "counterparty": {"account_id": "str", "bank": "str", "name": "str", "first_seen": "date_or_null"},
    "beneficiary": {"account_id": "str", "bank": "str", "name": "str"},
    "merchant": {"id": "str", "category": "str", "country": "str"},
    "account": {"account_id": "str", "customer_id": "str", "balance": "count"},
    "config": {"night_start": "ts", "night_end": "ts", "hold_capacity_per_hour": "count",
               "gap_timeout_ms": "count", "accounts": "accounts", "rules": "object"},
}

FIELDS = {
    "ANALYST_VERDICT": {"ref_seq": "seq", "verdict": "verdict"},
    "BENEFICIARY_ADD": {"customer": "customer", "beneficiary": "beneficiary"},
    "BILL_PAY": {"customer": "customer", "account_id": "str", "amount": "amount", "biller_category": "str"},
    "CARD_TXN": {"customer": "customer", "account_id": "str", "amount": "amount", "card_id": "str",
                 "merchant": "merchant", "entry_mode": "entry_mode"},
    "DEVICE_CHANGE": {"customer": "customer", "old_device_id": "str", "new_device_id": "str"},
    "LOGIN": {"customer": "customer", "device_id": "str", "geo": "str", "success": "bool"},
    "MFS_CASHOUT": {"customer": "customer", "account_id": "str", "amount": "amount", "agent_id": "str",
                    "geo": "str"},
    "PASSWORD_RESET": {"customer": "customer", "device_id": "str", "method": "str"},
    "REMITTANCE_IN": {"customer": "customer", "account_id": "str", "amount": "amount", "source_country": "str"},
    "RULES_UPDATE": {"rules": "object"},
    "SALARY_CREDIT": {"customer": "customer", "account_id": "str", "amount": "amount", "source": "str"},
    "SESSION_END": {},
    "SESSION_START": {"config": "config"},
    "SIM_SWAP": {"customer": "customer"},
    "TRANSFER": {"customer": "customer", "account_id": "str", "amount": "amount", "rail": "rail",
                 "device_id": "str", "geo": "str", "counterparty": "counterparty"},
}
EVENT_TYPES = set(FIELDS)
HAS_MEMO = {"TRANSFER", "MFS_CASHOUT"}


class BadEvent(Exception):
    def __init__(self, code, status=400):
        super().__init__(code)
        self.code = code
        self.status = status


def is_int(v):
    return type(v) is int


def parse_ts(v):
    if not isinstance(v, str) or not TS_RE.match(v):
        return None
    try:
        return datetime.strptime(v[:19], "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None


def parse_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return None
    try:
        return datetime.strptime(v, "%Y-%m-%d").date()
    except ValueError:
        return None


def tsec(dt):
    return int((dt - EPOCH).total_seconds())


def check_kind(v, kind):
    if kind in BLOCKS:
        check_block(v, BLOCKS[kind])
        return
    if kind == "accounts":
        if not isinstance(v, list):
            raise BadEvent("INVALID_FIELD")
        for a in v:
            check_block(a, BLOCKS["account"])
        return
    if kind == "str":
        ok = isinstance(v, str)
    elif kind == "count":
        ok = is_int(v) and v >= 0
    elif kind == "amount":
        ok = is_int(v) and v > 0
    elif kind == "seq":
        ok = is_int(v) and v >= 1
    elif kind == "bool":
        ok = isinstance(v, bool)
    elif kind == "ts":
        ok = parse_ts(v) is not None
    elif kind == "date_or_null":
        ok = parse_date(v) is not None
    elif kind == "object":
        ok = isinstance(v, dict)
    elif kind in ENUMS:
        ok = isinstance(v, str) and v in ENUMS[kind]
    else:
        ok = True
    if not ok:
        raise BadEvent("INVALID_FIELD")


def check_block(obj, spec):
    if not isinstance(obj, dict):
        raise BadEvent("INVALID_FIELD")
    for key, kind in spec.items():
        if key not in obj:
            raise BadEvent("MISSING_FIELD")
        v = obj[key]
        if v is None:
            if kind == "date_or_null":
                continue
            raise BadEvent("MISSING_FIELD")
        check_kind(v, kind)


def validate_envelope(ev):
    for key in ("session_id", "seq", "type", "ts", "received_at"):
        if ev.get(key) is None:
            raise BadEvent("MISSING_FIELD")
    if not isinstance(ev["type"], str):
        raise BadEvent("INVALID_FIELD")
    if ev["type"] not in EVENT_TYPES:
        raise BadEvent("UNKNOWN_TYPE")
    if not isinstance(ev["session_id"], str):
        raise BadEvent("INVALID_FIELD")
    check_kind(ev["seq"], "seq")
    t1 = parse_ts(ev["ts"])
    t2 = parse_ts(ev["received_at"])
    if t1 is None or t2 is None or t2 < t1:
        raise BadEvent("INVALID_FIELD")


def validate_fields(ev):
    typ = ev["type"]
    for key, kind in FIELDS[typ].items():
        if ev.get(key) is None:
            raise BadEvent("MISSING_FIELD")
        check_kind(ev[key], kind)
    if typ in HAS_MEMO and ev.get("memo") is not None and not isinstance(ev["memo"], str):
        raise BadEvent("INVALID_FIELD")


def fingerprint(ev):
    data = {k: v for k, v in ev.items() if k != "received_at"}
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def get(obj, path):
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def jtype(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "num"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return "list"
    return "obj"


def same(a, b):
    return a is not None and b is not None and jtype(a) == jtype(b) and a == b


def _failed(e):
    return e.get("success") is False


def _succeeded(e):
    return e.get("success") is True


def _big(e):
    return is_int(e.get("amount")) and e["amount"] >= 10000


def _small(e):
    return is_int(e.get("amount")) and e["amount"] <= 100


def _new_payee(e):
    return get(e, "counterparty.first_seen") is None


FEATURES = {}


def _feat(name, kind, types, key, window=None, inc=False, field=None, filt=None):
    FEATURES[name] = (kind, frozenset(types), key, window, inc, field, filt)


_feat("f.agents_90m", "distinct", ["MFS_CASHOUT"], "account_id", 90, True, "agent_id")
_feat("f.bills_20m", "count", ["BILL_PAY"], "account_id", 20)
_feat("f.card_30m", "count", ["CARD_TXN"], "card_id", 30)
_feat("f.card_cnt_5m", "count", ["CARD_TXN"], "card_id", 5)
_feat("f.card_count_10m", "count", ["CARD_TXN"], "card_id", 10)
_feat("f.card_max_120m", "max", ["CARD_TXN"], "card_id", 120, True, "amount")
_feat("f.card_max_30m", "max", ["CARD_TXN"], "card_id", 30, False, "amount")
_feat("f.card_txn_15m", "count", ["CARD_TXN"], "card_id", 15)
_feat("f.cash_count_60m", "count", ["MFS_CASHOUT"], "customer.id", 60)
_feat("f.cash_max_45m", "max", ["MFS_CASHOUT"], "account_id", 45, False, "amount")
_feat("f.cashouts_10m", "count", ["MFS_CASHOUT"], "account_id", 10)
_feat("f.cp_senders_30m", "distinct", ["TRANSFER"], "counterparty.account_id", 30, True, "account_id")
_feat("f.cust_amt_60m", "sum", ["TRANSFER", "LOGIN"], "customer.id", 60, False, "amount")
_feat("f.dev_big_60m", "count", ["TRANSFER", "MFS_CASHOUT"], "device_id", 60, False, None, _big)
_feat("f.dev_fail_30m", "count", ["LOGIN"], "device_id", 30, False, None, _failed)
_feat("f.dev_people_60m", "distinct", ["LOGIN", "TRANSFER"], "device_id", 60, False, "customer.id")
_feat("f.devices_60m", "distinct", ["LOGIN"], "customer.id", 60, False, "device_id")
_feat("f.failed_25m", "count", ["LOGIN"], "customer.id", 25, False, None, _failed)
for _n in (20, 30, 45, 60):
    _feat(f"f.failed_logins_{_n}m", "count", ["LOGIN"], "customer.id", _n, False, None, _failed)
_feat("f.last_memo", "last", ["TRANSFER"], "account_id", field="memo")
_feat("f.last_out_memo", "last", ["TRANSFER", "MFS_CASHOUT"], "account_id", field="memo")
_feat("f.last_reset_method", "last", ["PASSWORD_RESET"], "customer.id", field="method")
_feat("f.mins_since_device_change", "since", ["DEVICE_CHANGE"], "customer.id")
_feat("f.mins_since_fail", "since", ["LOGIN"], "customer.id", filt=_failed)
_feat("f.mins_since_login", "since", ["LOGIN"], "customer.id", filt=_succeeded)
_feat("f.mins_since_out", "since", OUT4, "account_id")
_feat("f.mins_since_reset", "since", ["PASSWORD_RESET"], "customer.id")
_feat("f.mins_since_sim_swap", "since", ["SIM_SWAP"], "customer.id")
_feat("f.new_device", "last", ["DEVICE_CHANGE"], "customer.id", field="new_device_id")
_feat("f.out_cnt_60m", "count", OUT4, "account_id", 60)
for _n in (10, 15, 20, 25, 30):
    _feat(f"f.out_count_{_n}m", "count", OUT4, "account_id", _n)
_feat("f.out_new_sum_90m", "sum", ["TRANSFER"], "account_id", 90, False, "amount", _new_payee)
_feat("f.out_sum_30m_inc", "sum", OUT4, "account_id", 30, True, "amount")
for _n in (15, 30, 60, 90):
    _feat(f"f.out_sum_{_n}m", "sum", OUT4, "account_id", _n, False, "amount")
_feat("f.payers_60m", "distinct", ["TRANSFER"], "counterparty.account_id", 60, False, "account_id")
_feat("f.senders_15m", "distinct", ["TRANSFER"], "counterparty.account_id", 15, True, "account_id")
_feat("f.senders_to_cp_60m", "distinct", ["TRANSFER"], "counterparty.account_id", 60, True, "account_id")
_feat("f.small_card_10m", "count", ["CARD_TXN"], "card_id", 10, False, None, _small)
_feat("f.tr_max_60m", "max", ["TRANSFER"], "account_id", 60, False, "amount")

BUILTINS = {
    "account.balance", "txn.hour", "txn.geo_is_home", "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new", "counterparty.first_seen_days", "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}

EVENT_FIELDS = {
    "event.type", "event.amount", "event.account_id", "event.customer.id", "event.customer.segment",
    "event.customer.age_band", "event.customer.account_age_days", "event.customer.last_active_days",
    "event.customer.avg_monthly_out", "event.customer.home_geo", "event.geo", "event.device_id",
    "event.rail", "event.memo", "event.counterparty.account_id", "event.counterparty.bank",
    "event.counterparty.name", "event.counterparty.first_seen", "event.agent_id", "event.card_id",
    "event.merchant.id", "event.merchant.category", "event.merchant.country", "event.entry_mode",
    "event.biller_category", "event.source", "event.source_country", "event.success",
    "event.old_device_id", "event.new_device_id", "event.method", "event.beneficiary.account_id",
    "event.beneficiary.bank", "event.beneficiary.name", "event.ref_seq", "event.verdict",
}


def compute_feature(name, cur, cur_t, history):
    kind, types, key, window, inc, field, filt = FEATURES[name]
    kv = get(cur, key)
    if kv is None:
        return None
    items = []
    for t, e in history:
        if e["type"] not in types or not same(get(e, key), kv):
            continue
        if filt is not None and not filt(e):
            continue
        if window is not None and not (cur_t - window * 60 <= t <= cur_t):
            continue
        items.append((t, e))
    if inc and cur["type"] in types and (filt is None or filt(cur)):
        items.append((cur_t, cur))
    if kind == "count":
        return len(items)
    if kind == "sum":
        return sum(e[field] for _, e in items if is_int(e.get(field)))
    if kind == "max":
        vals = [e[field] for _, e in items if is_int(e.get(field))]
        return max(vals) if vals else None
    if kind == "distinct":
        vals = set()
        for _, e in items:
            v = get(e, field)
            if v is not None:
                vals.add((jtype(v), json.dumps(v)))
        return len(vals)
    if not items:
        return None
    t_last, e_last = items[-1]
    if kind == "last":
        return get(e_last, field)
    return (cur_t - t_last) // 60


class FactContext:
    """Computes facts for one money-out event that reached the rule engine."""

    def __init__(self, sess, ev, cur_t, dt):
        self.sess = sess
        self.ev = ev
        self.cur_t = cur_t
        self.dt = dt
        self.cache = {}

    def __call__(self, name):
        if not isinstance(name, str):
            return None
        if name not in self.cache:
            try:
                self.cache[name] = self._compute(name)
            except Exception:
                self.cache[name] = None
        return self.cache[name]

    def _compute(self, name):
        ev = self.ev
        if name in EVENT_FIELDS:
            return get(ev, name[6:])
        if name in FEATURES:
            return compute_feature(name, ev, self.cur_t, self.sess.history)
        if name not in BUILTINS:
            return None
        typ = ev["type"]
        if name == "account.balance":
            return self.sess.balances.get(ev["account_id"])
        if name == "txn.hour":
            return self.dt.hour
        if name == "txn.geo_is_home":
            geo, home = ev.get("geo"), get(ev, "customer.home_geo")
            if geo is None or home is None:
                return None
            return geo == home
        if name == "txn.amount_pct_of_monthly_avg":
            avg = get(ev, "customer.avg_monthly_out")
            avg = avg if is_int(avg) else 0
            return ev["amount"] * 100 // max(1, avg)
        if typ != "TRANSFER":
            return None
        cp = ev["counterparty"]
        if name == "counterparty.is_new":
            return cp.get("first_seen") is None
        if name == "counterparty.first_seen_days":
            d = parse_date(cp.get("first_seen"))
            return None if d is None else (self.dt.date() - d).days
        if name == "counterparty.confirmed_fraud":
            return cp["account_id"] in self.sess.fraud_payees
        if name == "counterparty.mins_since_beneficiary_add":
            cid = get(ev, "customer.id")
            last = None
            for t, e in self.sess.history:
                if (e["type"] == "BENEFICIARY_ADD" and same(get(e, "customer.id"), cid)
                        and same(get(e, "beneficiary.account_id"), cp["account_id"])):
                    last = t
            return None if last is None else (self.cur_t - last) // 60
        return None


def norm_text(s):
    return unicodedata.normalize("NFC", s).lower()


def evaluate(cond, fact):
    if not isinstance(cond, dict):
        return False
    if "all" in cond:
        kids = cond["all"]
        return isinstance(kids, list) and all(evaluate(c, fact) for c in kids)
    if "any" in cond:
        kids = cond["any"]
        return isinstance(kids, list) and any(evaluate(c, fact) for c in kids)
    if "not" in cond:
        return not evaluate(cond["not"], fact)
    op = cond.get("op")
    x = fact(cond.get("fact"))
    if op == "is_missing":
        return x is None
    if x is None:
        return False
    v = cond.get("value")
    if op == "eq":
        return same(x, v)
    if op == "neq":
        return v is not None and jtype(x) == jtype(v) and x != v
    if op in ("gt", "gte", "lt", "lte"):
        if jtype(x) != "num" or jtype(v) != "num":
            return False
        if op == "gt":
            return x > v
        if op == "gte":
            return x >= v
        if op == "lt":
            return x < v
        return x <= v
    if op in ("in", "not_in"):
        if not isinstance(v, list):
            return False
        hit = any(same(x, e) for e in v)
        return hit if op == "in" else not hit
    if op == "contains_any":
        if not isinstance(v, list) or not isinstance(x, str):
            return False
        nx = norm_text(x)
        return any(isinstance(e, str) and norm_text(e) in nx for e in v)
    return False


def facts_read(cond, out):
    if not isinstance(cond, dict):
        return
    for key in ("all", "any"):
        if key in cond and isinstance(cond[key], list):
            for c in cond[key]:
                facts_read(c, out)
            return
    if "not" in cond:
        facts_read(cond["not"], out)
        return
    name = cond.get("fact")
    if isinstance(name, str) and (name in FEATURES or name in BUILTINS) and name not in out:
        out.append(name)


SEVERITY = {"APPROVE": 1, "HOLD": 2, "DECLINE": 3}


def fmt(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def ack():
    return {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}


class Ledger:
    """Bank state of one night."""

    def __init__(self, config):
        self.capacity = config["hold_capacity_per_hour"]
        self.balances = {a["account_id"]: a["balance"] for a in config["accounts"]}
        self.frozen = set()
        self.holds = {}
        self.hold_count = {}
        self.fraud_payees = set()
        self.history = []
        self.events = {}

    def money_in(self, ev):
        acct = ev["account_id"]
        self.balances[acct] += ev["amount"]
        return {"decision": "APPROVE", "reason_codes": ["NONE"], "matched_rules": [], "actions": [],
                "balance_after": self.balances[acct],
                "explanation": f"APPROVE: {ev['type']} of {ev['amount']} credited to {acct}; money coming in is always credited."}

    def verdict(self, ev):
        ref = ev["ref_seq"]
        hold = self.holds.get(ref)
        if hold and hold["open"]:
            hold["open"] = False
            if ev["verdict"] == "FRAUD":
                self.balances[hold["account"]] += hold["amount"]
            elif hold["to"] is not None:
                self.balances[hold["to"]] += hold["amount"]
        orig = self.events.get(ref)
        if ev["verdict"] == "FRAUD" and orig is not None and orig["type"] == "TRANSFER":
            self.fraud_payees.add(orig["counterparty"]["account_id"])

    def money_out(self, ev, seq, cur_t, dt, ruleset):
        acct = ev["account_id"]
        amount = ev["amount"]
        bal = self.balances[acct]
        if acct in self.frozen:
            return {"decision": "DECLINE", "reason_codes": ["ACCOUNT_FROZEN"], "matched_rules": [],
                    "actions": [], "balance_after": bal,
                    "explanation": f"DECLINE: account {acct} is frozen."}
        if bal < amount:
            return {"decision": "DECLINE", "reason_codes": ["INSUFFICIENT_FUNDS"], "matched_rules": [],
                    "actions": [], "balance_after": bal,
                    "explanation": f"DECLINE: available balance {bal} is lower than the amount {amount}."}

        fact = FactContext(self, ev, cur_t, dt)
        rules = ruleset.ready_rules() if ruleset is not None else []
        default = ruleset.default if ruleset is not None else {"decision": "APPROVE", "reason": "NONE"}

        names = []
        for r in rules:
            facts_read(r["when"], names)
        facts = {n: fact(n) for n in names}

        matched = []
        for r in rules:
            if evaluate(r["when"], fact):
                matched.append(r)
                if r["stop"]:
                    break

        if matched:
            decision = max((r["decision"] for r in matched), key=lambda d: SEVERITY.get(d, 0))
            reasons = []
            for r in matched:
                if r["reason"] != "NONE" and r["reason"] not in reasons:
                    reasons.append(r["reason"])
            reasons = reasons or ["NONE"]
            who = ", ".join(r["id"] for r in matched)
        else:
            decision = default.get("decision", "APPROVE")
            reasons = [default.get("reason", "NONE")]
            who = "default"
        matched_ids = [r["id"] for r in matched]
        note = ""

        if decision == "HOLD":
            hour = ev["ts"][:13]
            used = self.hold_count.get(hour, 0)
            if used >= self.capacity:
                decision = "APPROVE"
                reasons = ["HOLD_CAPACITY_EXCEEDED"]
                note = " Analyst hold capacity for this hour is used up, so it is approved."
            else:
                self.hold_count[hour] = used + 1

        actions = []
        if decision == "DECLINE" and any(r["decision"] == "DECLINE" and r["freeze"] for r in matched):
            actions = [{"type": "FREEZE", "account_id": acct}]
            self.frozen.add(acct)

        to = None
        if ev["type"] == "TRANSFER" and ev["rail"] == "INTERNAL":
            to = ev["counterparty"]["account_id"]
        if decision == "APPROVE":
            self.balances[acct] -= amount
            if to is not None:
                self.balances[to] += amount
        elif decision == "HOLD":
            self.balances[acct] -= amount
            self.holds[seq] = {"account": acct, "amount": amount, "to": to, "open": True}

        fact_text = ", ".join(f"{k}={fmt(v)}" for k, v in facts.items())
        explanation = f"{decision} by {who} ({', '.join(reasons)}); facts: {fact_text or 'none'}.{note}"
        return {"decision": decision, "reason_codes": reasons, "matched_rules": matched_ids,
                "actions": actions, "balance_after": self.balances[acct], "facts": facts,
                "explanation": explanation}
