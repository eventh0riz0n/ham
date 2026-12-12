"""HAM topic cards + nightly review (opt-in; ``cards_enabled`` defaults to false).

Nightly (a script run by a scheduler, never at reply time):
  1. Active non-episode facts are grouped into topics locally: cosine on the
     stored fastembed vectors plus tf-idf on words (proper names), capped
     average-linkage clustering. Deterministic, no model call.
  2. For every new or changed topic one LLM call (the 'review' prompt in
     prompts.py) writes a card: current state, decisions, what changed, open
     items, contradictions, every line citing fact ids. The same call proposes
     housekeeping items (duplicate / contradiction / outdated / noise) whose
     only action is "replace" (the fact is superseded and stays as history;
     nothing is hard-deleted).
  3. Cards live in a sidecar SQLite file next to the HAM DB. The job opens the
     HAM DB read-only; applying housekeeping is a separate, explicit step.

Incremental: a card is regenerated only when its member set changed (fact
superseded/forgotten, edited, or a new fact joined it). New facts join the card
of the fact they superseded, else the most similar card above the clustering
threshold, else they wait in a pool until enough of them form a new topic.

Reply time: no model call and no extra search. The gated recall lists the
turn already computed (planner queries or the plain query) vote for the card
that contains their facts; at most one card, only when >= ``min_hits``
distinct hits fall into it, rendered within ``max_chars``.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import prompts as _prompts

CARD_KINDS_EXCLUDED = ("episode",)
CLUSTER_THRESHOLD = 0.14     # mean combined similarity needed to merge two groups
CLUSTER_CAP = 50             # max facts per topic at build time
SPLIT_AT = 70                # incremental: a card above this is re-split
MIN_CARD_FACTS = 5           # smaller groups get no card (facts still recalled)
RETIRE_BELOW = 3             # an existing card with fewer members is retired
EMB_WEIGHT = 0.35            # combined sim = w*cos(emb) + (1-w)*cos(tfidf)
DEFAULT_MAX_CHARS = 1400
DEFAULT_MIN_HITS = 2
FACT_CHARS_IN_PROMPT = 600
HISTORY_PER_CARD = 8
HOUSEKEEPING_TYPES = ("duplicate", "contradiction", "outdated", "noise")
CONFIDENCE_LEVELS = ("high", "medium", "low")
# Housekeeping routes: 'auto' may be applied by --apply-auto, 'owner' is listed
# in the weekly digest for the owner's decision, 'skip' is only logged.
ROUTES = ("auto", "owner", "skip")

_STOP = _prompts.STOPWORDS
_fold = _prompts.fold


def stopwords(extra: Optional[Iterable[str]] = None) -> frozenset:
    """prompts.STOPWORDS plus the ``extra_stopwords`` config list (folded)."""
    if not extra:
        return _STOP
    if isinstance(extra, str):
        extra = [extra]
    return _STOP | frozenset(_fold(str(w)).strip() for w in extra if str(w).strip())


def tokens(text: str, stop: frozenset = _STOP) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9_.-]*[a-z0-9]|[a-z]", _fold(text))
            if len(w) >= 3 and w not in stop and not w.isdigit()]


def _unpack(blob: bytes):
    import numpy as np
    return np.frombuffer(blob, dtype="<f4", count=len(blob) // 4).astype("float32")


# -- reading the HAM DB (read-only) ------------------------------------------

def open_ro(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect("file:" + str(Path(path).expanduser()) + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def load_facts(con: sqlite3.Connection, emb_model: str) -> List[Dict[str, Any]]:
    """Active non-episode facts with a current-model embedding."""
    rows = con.execute(
        "SELECT id, text, kind, importance, created_at, updated_at, embedding, emb_model "
        "FROM facts WHERE status='active' AND kind NOT IN (%s) ORDER BY id"
        % ",".join("?" * len(CARD_KINDS_EXCLUDED)), CARD_KINDS_EXCLUDED,
    ).fetchall()
    out = []
    for r in rows:
        if r["embedding"] is None or r["emb_model"] != emb_model:
            continue
        out.append({"id": r["id"], "text": r["text"], "kind": r["kind"],
                    "importance": r["importance"], "created_at": r["created_at"],
                    "updated_at": r["updated_at"], "emb": _unpack(r["embedding"])})
    return out


def predecessors(con: sqlite3.Connection) -> Dict[int, List[Dict[str, Any]]]:
    """new_id -> superseded rows that point to it (history for 'what changed')."""
    out: Dict[int, List[Dict[str, Any]]] = {}
    for r in con.execute(
        "SELECT id, text, kind, superseded_by, invalidated_at, created_at FROM facts "
        "WHERE status='superseded' AND superseded_by IS NOT NULL"
    ):
        out.setdefault(int(r["superseded_by"]), []).append(dict(r))
    return out


# -- topic grouping ----------------------------------------------------------

def fit_vocab(texts: Sequence[str], max_df: float = 0.06, min_df: int = 2,
              stop: frozenset = _STOP) -> Dict[str, Any]:
    df: Dict[str, int] = {}
    for t in texts:
        for w in set(tokens(t, stop)):
            df[w] = df.get(w, 0) + 1
    n = max(1, len(texts))
    terms = sorted(w for w, c in df.items() if min_df <= c <= max(min_df, max_df * n))
    return {"terms": terms, "idf": [math.log((1 + n) / (1 + df[w])) + 1.0 for w in terms], "n": n}


def features(facts: Sequence[Dict[str, Any]], vocab: Dict[str, Any]):
    """Rows: [sqrt(w)*emb_n, sqrt(1-w)*tfidf_n] so that X @ X.T = combined cosine.

    Only vocabulary terms count, so stopwords matter only when the vocabulary
    is fitted (fit_vocab).
    """
    import numpy as np
    index = {w: i for i, w in enumerate(vocab["terms"])}
    idf = np.array(vocab["idf"], dtype="float32")
    E = np.stack([f["emb"] for f in facts]).astype("float32") if facts else np.zeros((0, 384), "float32")
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    T = np.zeros((len(facts), len(index)), dtype="float32")
    for i, f in enumerate(facts):
        for w in tokens(f["text"]):
            j = index.get(w)
            if j is not None:
                T[i, j] += 1.0
    T = np.where(T > 0, 1.0 + np.log(np.maximum(T, 1.0)), 0.0) * idf
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    return np.hstack([math.sqrt(EMB_WEIGHT) * E, math.sqrt(1 - EMB_WEIGHT) * T]).astype("float32")


def cluster(X, threshold: float = CLUSTER_THRESHOLD, cap: int = CLUSTER_CAP) -> List[List[int]]:
    """Capped average-linkage agglomeration on X @ X.T; returns lists of row indices."""
    import numpy as np
    n = X.shape[0]
    if n == 0:
        return []
    S = (X @ X.T).astype("float64")
    np.fill_diagonal(S, -np.inf)
    size = np.ones(n)
    groups: Dict[int, List[int]] = {i: [i] for i in range(n)}
    while True:
        flat = int(np.argmax(S))
        i, j = divmod(flat, n)
        if not np.isfinite(S[i, j]) or S[i, j] < threshold:
            break
        if size[i] + size[j] > cap:
            S[i, j] = S[j, i] = -np.inf
            continue
        row = (size[i] * S[i] + size[j] * S[j]) / (size[i] + size[j])
        blocked = ~np.isfinite(S[i]) | ~np.isfinite(S[j])   # keep capped pairs blocked
        row[blocked] = -np.inf
        S[i, :] = row
        S[:, i] = row
        S[i, i] = -np.inf
        S[j, :] = -np.inf
        S[:, j] = -np.inf
        size[i] += size[j]
        size[j] = 0
        groups[i].extend(groups.pop(j))
    return sorted((sorted(g) for g in groups.values()), key=lambda g: (-len(g), g[0]))


# -- sidecar card store --------------------------------------------------------

_CARD_SCHEMA = """
CREATE TABLE IF NOT EXISTS cards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    status TEXT NOT NULL DEFAULT 'active',          -- active | retired
    title TEXT NOT NULL DEFAULT '',
    keywords TEXT NOT NULL DEFAULT '',
    body_json TEXT NOT NULL DEFAULT '',             -- review output (validated)
    housekeeping_json TEXT NOT NULL DEFAULT '[]',   -- validated proposals
    fact_ids TEXT NOT NULL DEFAULT '[]',
    signature TEXT NOT NULL DEFAULT '',             -- of current members
    built_signature TEXT NOT NULL DEFAULT '',       -- of members when body was written
    built_at INTEGER,
    facts_as_of INTEGER,
    model TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS card_members (
    fact_id INTEGER PRIMARY KEY,
    card_id INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_card_members_card ON card_members(card_id);
CREATE TABLE IF NOT EXISTS card_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS card_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at INTEGER NOT NULL,
    finished_at INTEGER,
    details TEXT NOT NULL DEFAULT '{}'
);
"""


def signature(facts: Iterable[Dict[str, Any]]) -> str:
    items = sorted((int(f["id"]), int(f["updated_at"])) for f in facts)
    return hashlib.sha1(json.dumps(items).encode()).hexdigest()[:16]


class CardStore:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(_CARD_SCHEMA)
        self.conn.commit()
        self.lock = threading.Lock()

    def close(self):
        self.conn.close()

    def meta(self, key: str, default=None):
        row = self.conn.execute("SELECT value FROM card_meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key: str, value) -> None:
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO card_meta(key, value) VALUES (?, ?)",
                              (key, json.dumps(value, ensure_ascii=False)))
            self.conn.commit()

    def active_cards(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM cards WHERE status='active' ORDER BY id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["fact_ids"] = json.loads(d["fact_ids"] or "[]")
            out.append(d)
        return out

    def new_card(self, fact_ids: List[int], sig: str) -> int:
        now = int(time.time())
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO cards(fact_ids, signature, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (json.dumps(sorted(fact_ids)), sig, now, now))
            cid = int(cur.lastrowid)
            self.conn.executemany("INSERT OR REPLACE INTO card_members(fact_id, card_id) VALUES (?, ?)",
                                  [(int(f), cid) for f in fact_ids])
            self.conn.commit()
        return cid

    def set_members(self, card_id: int, fact_ids: List[int], sig: str) -> None:
        now = int(time.time())
        with self.lock:
            self.conn.execute("DELETE FROM card_members WHERE card_id=?", (card_id,))
            self.conn.executemany("INSERT OR REPLACE INTO card_members(fact_id, card_id) VALUES (?, ?)",
                                  [(int(f), card_id) for f in fact_ids])
            self.conn.execute("UPDATE cards SET fact_ids=?, signature=?, updated_at=? WHERE id=?",
                              (json.dumps(sorted(int(f) for f in fact_ids)), sig, now, card_id))
            self.conn.commit()

    def retire(self, card_id: int) -> None:
        with self.lock:
            self.conn.execute("DELETE FROM card_members WHERE card_id=?", (card_id,))
            self.conn.execute("UPDATE cards SET status='retired', updated_at=? WHERE id=?",
                              (int(time.time()), card_id))
            self.conn.commit()

    def save_body(self, card_id: int, body: Dict[str, Any], housekeeping: List[Dict[str, Any]],
                  sig: str, facts_as_of: int, model: str) -> None:
        now = int(time.time())
        with self.lock:
            self.conn.execute(
                "UPDATE cards SET title=?, keywords=?, body_json=?, housekeeping_json=?, built_signature=?, "
                "built_at=?, facts_as_of=?, model=?, updated_at=? WHERE id=?",
                (body.get("title", ""), " ".join(body.get("keywords", [])),
                 json.dumps(body, ensure_ascii=False), json.dumps(housekeeping, ensure_ascii=False),
                 sig, now, facts_as_of, model, now, card_id))
            self.conn.commit()

    def log_run(self, started: int, details: Dict[str, Any]) -> None:
        with self.lock:
            self.conn.execute("INSERT INTO card_runs(started_at, finished_at, details) VALUES (?, ?, ?)",
                              (started, int(time.time()), json.dumps(details, ensure_ascii=False)))
            self.conn.commit()


# -- review payload / parsing / rendering ---------------------------------------

# (body key, rendered label) in rendering priority order: when a card is over
# budget, lines are dropped from the last non-empty section first.
SECTIONS = (("state", "State"), ("decisions", "Decisions"), ("contradictions", "Contradictions"),
            ("open", "Open"), ("changes", "Changes"))


def _day(ts: Optional[int]) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(ts)) if ts else "?"


def build_card_payload(facts: Sequence[Dict[str, Any]], history: Sequence[Dict[str, Any]],
                       previous: Optional[Dict[str, Any]] = None, previous_built_at: Optional[int] = None) -> str:
    lines = ["Active facts (oldest first):"]
    for f in sorted(facts, key=lambda x: (x["created_at"], x["id"])):
        upd = "" if f["updated_at"] == f["created_at"] else f", changed {_day(f['updated_at'])}"
        lines.append(f"[#{f['id']}] ({f['kind']}, from {_day(f['created_at'])}{upd}) "
                     f"{f['text'][:FACT_CHARS_IN_PROMPT]}")
    if history:
        lines.append("\nEarlier, invalidated versions (for 'changes' only):")
        for h in history:
            lines.append(f"[#{h['id']}] (invalidated {_day(h.get('invalidated_at'))}, replaced by "
                         f"#{h.get('superseded_by')}) {h['text'][:400]}")
    if previous:
        lines.append(f"\nPrevious version of the card (from {_day(previous_built_at)}):\n"
                     + json.dumps({k: previous.get(k) for k, _ in SECTIONS}, ensure_ascii=False))
    return "\n".join(lines)


_CITE = re.compile(r"#(\d+)")


def parse_card(text: str, member_ids: Set[int], history_ids: Set[int],
               kinds: Dict[int, str]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """Validated (body, housekeeping, stats). Lines without a valid citation are dropped."""
    stats = {"lines": 0, "dropped_uncited": 0, "hk_in": 0, "hk_invalid": 0}
    try:
        m = re.search(r"\{.*\}", text or "", re.S)
        obj = json.loads(m.group(0)) if m else None
    except Exception:
        obj = None
    if not isinstance(obj, dict):
        return None, [], stats
    allowed = member_ids | history_ids
    body: Dict[str, Any] = {"title": str(obj.get("title") or "")[:80].strip(),
                            "keywords": [str(x)[:40] for x in (obj.get("keywords") or [])
                                         if isinstance(x, (str, int))][:10]}
    for key, _ in SECTIONS:
        kept = []
        for line in obj.get(key) or []:
            if not isinstance(line, str) or not line.strip():
                continue
            stats["lines"] += 1
            cited = {int(x) for x in _CITE.findall(line)}
            if not cited & allowed:
                stats["dropped_uncited"] += 1
                continue
            kept.append(" ".join(line.split())[:400])
        body[key] = kept[:4]
    hk = []
    for item in obj.get("housekeeping") or []:
        stats["hk_in"] += 1
        if not isinstance(item, dict):
            stats["hk_invalid"] += 1
            continue
        typ = str(item.get("type") or "")
        try:
            replace = [int(x) for x in item.get("replace") or []]
            keep = [int(x) for x in item.get("keep") or []]
        except (TypeError, ValueError):
            stats["hk_invalid"] += 1
            continue
        if (typ not in HOUSEKEEPING_TYPES or not replace or not set(replace) <= member_ids
                or not set(keep) <= member_ids or set(replace) & set(keep)
                or (typ != "noise" and not keep)):
            stats["hk_invalid"] += 1
            continue
        conf = str(item.get("confidence") or "low")
        touches = bool(item.get("touches_decision")) or any(
            kinds.get(r) in ("decision", "user_pref") for r in replace)
        hk.append({"type": typ, "replace": replace, "keep": keep, "confidence": conf,
                   "touches_decision": touches, "reason": str(item.get("reason") or "")[:300],
                   "route": housekeeping_route(typ, conf, touches)})
    if not any(body[k] for k, _ in SECTIONS):
        return None, hk, stats
    return body, hk, stats


def housekeeping_route(typ: str, confidence: str, touches_decision: bool) -> str:
    """Policy: what may be applied without asking the owner.

    auto  - high-confidence duplicates (any kind: the kept fact carries the
            content) and high-confidence noise/outdated/contradiction NOT
            touching the owner's decisions or preferences; applied as
            supersede, history kept
    owner - contradictions/outdated touching the owner's decisions or
            preferences (weekly short list, never applied automatically)
    skip  - everything else (logged only)
    """
    if confidence != "high":
        return "skip"
    if typ == "duplicate":
        return "auto"
    if touches_decision:
        return "owner" if typ in ("contradiction", "outdated") else "skip"
    return "auto"


def render_card(card: Dict[str, Any], max_chars: int = DEFAULT_MAX_CHARS) -> str:
    body = card.get("body") or {}
    head = (f"## HAM topic card: {body.get('title') or card.get('title') or 'topic'}\n"
            f"(nightly review of facts up to {_day(card.get('facts_as_of'))}; facts below may be newer)")
    sections = [(label, list(body.get(key) or [])) for key, label in SECTIONS]

    def text_of(secs):
        parts = [head]
        for label, lines in secs:
            if lines:
                parts.append(label + ":\n" + "\n".join("- " + x for x in lines))
        return "\n".join(parts)

    out = text_of(sections)
    # Over budget: drop the last line of the lowest-priority non-empty section first.
    while len(out) > max_chars and any(lines for _, lines in sections):
        for label, lines in reversed(sections):
            if lines:
                lines.pop()
                break
        out = text_of(sections)
    return out[:max_chars]


# -- reply-time selection -------------------------------------------------------

def vote(lists: Sequence[Sequence[int]], member_of: Dict[int, int]) -> Dict[int, Tuple[float, Set[int]]]:
    acc: Dict[int, Tuple[float, Set[int]]] = {}
    for lst in lists:
        for rank, fid in enumerate(lst):
            cid = member_of.get(int(fid))
            if cid is None:
                continue
            score, hits = acc.get(cid, (0.0, set()))
            hits.add(int(fid))
            acc[cid] = (score + 1.0 / (rank + 1), hits)
    return acc


def select_card_id(lists: Sequence[Sequence[int]], member_of: Dict[int, int],
                   min_hits: int = DEFAULT_MIN_HITS, exclude: Optional[Set[int]] = None) -> Optional[int]:
    acc = vote(lists, member_of)
    ok = [(s, len(h), -cid, cid) for cid, (s, h) in acc.items()
          if len(h) >= min_hits and cid not in (exclude or set())]
    return max(ok)[3] if ok else None


class CardIndex:
    """Read-only view of the sidecar used at reply time; reloads when the file changes."""

    def __init__(self, path: str | Path, *, max_chars: int = DEFAULT_MAX_CHARS,
                 min_hits: int = DEFAULT_MIN_HITS):
        self.path = Path(path).expanduser()
        self.max_chars = max_chars
        self.min_hits = min_hits
        self._stamp: Optional[Tuple[float, float]] = None
        self._member_of: Dict[int, int] = {}
        self._cards: Dict[int, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _file_stamp(self) -> Optional[Tuple[float, float]]:
        try:
            main = self.path.stat().st_mtime
        except OSError:
            return None
        try:
            wal = Path(str(self.path) + "-wal").stat().st_mtime
        except OSError:
            wal = 0.0
        return (main, wal)

    def _refresh(self) -> None:
        stamp = self._file_stamp()
        if stamp == self._stamp:
            return
        member_of: Dict[int, int] = {}
        cards: Dict[int, Dict[str, Any]] = {}
        if stamp is not None:
            con = open_ro(self.path)
            try:
                for r in con.execute("SELECT * FROM cards WHERE status='active' AND body_json != ''"):
                    cards[int(r["id"])] = {"id": int(r["id"]), "title": r["title"],
                                           "facts_as_of": r["facts_as_of"], "body": json.loads(r["body_json"])}
                for fid, cid in con.execute("SELECT fact_id, card_id FROM card_members"):
                    if int(cid) in cards:
                        member_of[int(fid)] = int(cid)
            finally:
                con.close()
        self._member_of, self._cards, self._stamp = member_of, cards, stamp

    def select(self, lists: Sequence[Sequence[int]], exclude: Optional[Set[int]] = None
               ) -> Optional[Tuple[int, str]]:
        with self._lock:
            self._refresh()
            cid = select_card_id(lists, self._member_of, self.min_hits, exclude)
            if cid is None:
                return None
            return cid, render_card(self._cards[cid], self.max_chars)


# -- review LLM caller -------------------------------------------------------------

def review_llm_caller(provider: str = "", model: str = "", effort: str = "",
                      timeout: float = 300.0) -> Callable[[str, str], Tuple[str, Dict[str, Any]]]:
    """(instructions, payload) -> (text, usage) via the host auxiliary client.

    Empty provider/model resolve like extraction: the auxiliary 'compression'
    task model. Empty effort leaves reasoning to the model's default.
    """
    def _call(instructions: str, payload: str) -> Tuple[str, Dict[str, Any]]:
        from .extract import call_host_llm
        t0 = time.monotonic()
        resp = call_host_llm(
            task=None if provider else "compression",
            provider=provider or None, model=model or None,
            messages=[{"role": "system", "content": instructions}, {"role": "user", "content": payload}],
            temperature=0.0, max_tokens=12000, timeout=timeout,
            extra_body={"response_format": {"type": "json_object"}},
            reasoning_config={"enabled": True, "effort": effort} if effort else None,
            allow_fallback=False,
        )
        content = resp.choices[0].message.content
        if isinstance(content, list):
            content = "".join(p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "") for p in content)
        usage = getattr(resp, "usage", None)
        u: Dict[str, Any] = {"s": round(time.monotonic() - t0, 1)}
        if usage is not None:
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                u[k] = getattr(usage, k, None)
            det = getattr(usage, "completion_tokens_details", None)
            if det is not None:
                u["reasoning_tokens"] = getattr(det, "reasoning_tokens", None)
        return content or "", u
    return _call


# -- nightly job -------------------------------------------------------------------

_JSONL_LOCK = threading.Lock()


def _pick_history(member_ids: Set[int], preds: Dict[int, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    hist = [h for fid in member_ids for h in preds.get(fid, [])]
    hist.sort(key=lambda h: -(h.get("invalidated_at") or 0))
    return hist[:HISTORY_PER_CARD]


def plan_membership(facts: List[Dict[str, Any]], cs: CardStore, preds: Dict[int, List[Dict[str, Any]]],
                    log: Callable[[str], None] = print, stop: frozenset = _STOP) -> Dict[str, Any]:
    """Update card membership (no model call). Returns counters."""
    import numpy as np
    by_id = {f["id"]: f for f in facts}
    stats = {"facts": len(facts), "new_cards": 0, "retired": 0, "split": 0, "joined_lineage": 0,
             "joined_similar": 0, "pool": 0, "removed_members": 0, "mode": ""}
    cards = cs.active_cards()
    if not cards:
        stats["mode"] = "full"
        vocab = fit_vocab([f["text"] for f in facts], stop=stop)
        cs.set_meta("vocab", vocab)
        X = features(facts, vocab)
        groups = cluster(X)
        for g in groups:
            if len(g) >= MIN_CARD_FACTS:
                ids = [facts[i]["id"] for i in g]
                cs.new_card(ids, signature(by_id[x] for x in ids))
                stats["new_cards"] += 1
        # Attach leftovers to the most similar card now; otherwise the first
        # incremental night would do it and mark almost every card dirty.
        for _ in range(5):   # joins shift card means; stop at a fixpoint
            inc = plan_membership(facts, cs, preds, log, stop)
            stats["joined_similar"] += inc["joined_similar"]
            stats["new_cards"] += inc["new_cards"]
            stats["pool"] = inc["pool"]
            if not inc["joined_similar"] and not inc["new_cards"]:
                break
        return stats
    stats["mode"] = "incremental"
    vocab = cs.meta("vocab")
    old_member_of = {fid: c["id"] for c in cards for fid in c["fact_ids"]}
    members: Dict[int, List[int]] = {}
    for c in cards:
        keep = [fid for fid in c["fact_ids"] if fid in by_id]
        stats["removed_members"] += len(c["fact_ids"]) - len(keep)
        members[c["id"]] = keep
    assigned = {fid for ids in members.values() for fid in ids}
    new = [f for f in facts if f["id"] not in assigned]
    rest = []
    for f in new:   # lineage first: a replacement joins the card of the fact it replaced
        home = next((old_member_of[p["id"]] for p in preds.get(f["id"], []) if p["id"] in old_member_of), None)
        if home is not None and home in members:
            members[home].append(f["id"])
            stats["joined_lineage"] += 1
        else:
            rest.append(f)
    if rest:
        X_new = features(rest, vocab)
        card_ids = [cid for cid, ids in members.items() if ids]
        best = np.full(len(rest), -1.0)
        best_c = np.full(len(rest), -1)
        for cid in card_ids:
            Xc = features([by_id[x] for x in members[cid]], vocab)
            sims = (X_new @ Xc.T).mean(axis=1)
            better = sims > best
            best[better] = sims[better]
            best_c[better] = cid
        pool = []
        for f, s, cid in zip(rest, best, best_c):
            if cid >= 0 and s >= CLUSTER_THRESHOLD:
                members[int(cid)].append(f["id"])
                stats["joined_similar"] += 1
            else:
                pool.append(f)
        if pool:
            for g in cluster(features(pool, vocab)):
                if len(g) >= MIN_CARD_FACTS:
                    ids = [pool[i]["id"] for i in g]
                    cs.new_card(ids, signature(by_id[x] for x in ids))
                    stats["new_cards"] += 1
                else:
                    stats["pool"] += len(g)
    for cid, ids in members.items():
        if len(ids) < RETIRE_BELOW:
            cs.retire(cid)
            stats["retired"] += 1
            continue
        if len(ids) > SPLIT_AT:
            sub = [by_id[x] for x in ids]
            parts = cluster(features(sub, vocab))
            cs.retire(cid)
            stats["split"] += 1
            for g in parts:
                if len(g) >= MIN_CARD_FACTS:
                    pids = [sub[i]["id"] for i in g]
                    cs.new_card(pids, signature(by_id[x] for x in pids))
                    stats["new_cards"] += 1
            continue
        cs.set_members(cid, ids, signature(by_id[x] for x in ids))
    return stats


def run_nightly(ham_db: str | Path, cards_db: str | Path, *, caller=None, emb_model: str,
                max_calls: int = 60, workers: int = 4, dry_run: bool = False,
                model_label: str = "", instructions: Optional[str] = None,
                extra_stopwords: Optional[Iterable[str]] = None,
                log: Callable[[str], None] = print, out_jsonl: Optional[str] = None) -> Dict[str, Any]:
    """Membership update + regeneration of dirty cards. The HAM DB is only read.

    `instructions` defaults to the rendered 'review' prompt (prompts.py).
    """
    started = int(time.time())
    instructions = instructions or _prompts.render("review")
    stop = stopwords(extra_stopwords)
    con = open_ro(ham_db)
    try:
        facts = load_facts(con, emb_model)
        preds = predecessors(con)
        as_of = int(con.execute("SELECT MAX(created_at) FROM facts").fetchone()[0] or started)
    finally:
        con.close()
    by_id = {f["id"]: f for f in facts}
    cs = CardStore(cards_db)
    stats = plan_membership(facts, cs, preds, log, stop)
    cards = cs.active_cards()
    dirty = [c for c in cards if c["signature"] != c["built_signature"]]
    dirty.sort(key=lambda c: (c["built_signature"] != "", -len(c["fact_ids"])))  # never-built first
    stats.update(cards=len(cards), dirty=len(dirty), facts_in_cards=sum(len(c["fact_ids"]) for c in cards))
    todo = dirty[:max_calls]
    stats["deferred"] = len(dirty) - len(todo)
    usage_rows: List[Dict[str, Any]] = []
    if not dry_run and caller is not None and todo:
        def job(c):
            mids = set(c["fact_ids"])
            hist = _pick_history(mids, preds)
            prev = json.loads(c["body_json"]) if c["body_json"] else None
            payload = build_card_payload([by_id[x] for x in c["fact_ids"]], hist, prev, c["built_at"])
            try:
                text, usage = caller(instructions, payload)
                err = None
            except Exception as e:  # noqa: BLE001
                text, usage, err = "", {}, f"{type(e).__name__}: {str(e)[:200]}"
            body, hk, pstats = parse_card(text, mids, {h["id"] for h in hist},
                                          {x: by_id[x]["kind"] for x in mids})
            if body is not None:
                cs.save_body(c["id"], body, hk, c["signature"], as_of, model_label)
            row = {"card_id": c["id"], "facts": len(mids), "history": len(hist), "payload_chars": len(payload),
                   "ok": body is not None, "err": err, "usage": usage, "parse": pstats,
                   "housekeeping": hk, "title": (body or {}).get("title", "")}
            if out_jsonl:
                with _JSONL_LOCK:
                    with open(out_jsonl, "a") as fh:
                        fh.write(json.dumps({**row, "raw": text}, ensure_ascii=False) + "\n")
            log(f"card {c['id']:4d} facts={len(mids):2d} ok={row['ok']} {usage.get('s')}s err={err} "
                f"title={row['title'][:50]!r}")
            return row
        with concurrent.futures.ThreadPoolExecutor(max(1, workers)) as ex:
            usage_rows = list(ex.map(job, todo))
    stats["calls"] = len(usage_rows)
    stats["ok"] = sum(1 for r in usage_rows if r["ok"])
    for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
        stats[k] = sum(int((r["usage"] or {}).get(k) or 0) for r in usage_rows)
    stats["llm_seconds_sum"] = round(sum(float((r["usage"] or {}).get("s") or 0) for r in usage_rows), 1)
    stats["wall_s"] = int(time.time()) - started
    stats["facts_as_of"] = as_of
    stats["dry_run"] = dry_run
    cs.log_run(started, stats)
    cs.close()
    return stats


def housekeeping_items(cards_db: str | Path) -> List[Dict[str, Any]]:
    con = open_ro(cards_db)
    try:
        out = []
        for r in con.execute("SELECT id, title, housekeeping_json FROM cards WHERE status='active'"):
            for item in json.loads(r["housekeeping_json"] or "[]"):
                out.append({"card_id": r["id"], "card_title": r["title"], **item})
        return out
    finally:
        con.close()


def apply_housekeeping(store, items: Sequence[Dict[str, Any]], *, routes=("auto",)) -> Dict[str, int]:
    """Apply proposals through the HamStore API (supersede/invalidate only; history kept).

    duplicate/contradiction/outdated: old -> superseded_by the kept fact (via
    supersede() with the kept fact's exact text, which links to the existing row);
    noise: invalidate(). Facts no longer active are skipped.
    """
    done = {"superseded": 0, "invalidated": 0, "skipped": 0}
    for it in items:
        if it.get("route") not in routes:
            continue
        keep = it["keep"][0] if it.get("keep") else None
        for old in it["replace"]:
            row = store.get(old)
            kept = store.get(keep) if keep else None
            if not row or row["status"] != "active" or (keep and (not kept or kept["status"] != "active")):
                done["skipped"] += 1
                continue
            if kept:
                if store.supersede(old, kept["text"], source="housekeeping") == keep:
                    done["superseded"] += 1
                else:
                    done["skipped"] += 1
            else:
                store.invalidate(old, reason="housekeeping:" + it["type"] + ": " + it.get("reason", "")[:200])
                done["invalidated"] += 1
    return done
