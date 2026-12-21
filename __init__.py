"""HAM — Hermes Advanced Memory as a native MemoryProvider plugin.

HAM plugs into the host's memory lifecycle:

  prefetch()        — hybrid recall of relevant facts, injected each turn
                      (optionally planner queries and one topic card)
  sync_turn()       — buffers completed turns (no writes yet)
  on_session_end()  — journal the turns, then one cheap LLM call: extract
                      facts, reconcile (add/update/supersede), episode summary
  on_pre_compress() — same extraction before context compression discards turns
  on_memory_write() — mirrors built-in MEMORY.md/USER.md writes as facts

Storage: $HERMES_HOME/memory/ham_v2.db (SQLite, FTS5, numpy cosine — no
sqlite-vec, no external embedding APIs). See store.py for rationale.

To adapt HAM to your agent see prompts.py (every LLM instruction, with
{owner}/{assistant} placeholders) and the README section "Adapt HAM to
your agent".

Config (all optional), in config.yaml:

  memory:
    provider: ham
  plugins:
    ham:
      owner_name: ""            # who the agent works for; empty = "the user"
      assistant_name: ""        # the agent itself; empty = "the assistant"
      prompts: {}               # optional full overrides: extract/alias/planner/review
      ack_words: []             # extra bare acknowledgements that skip the planner
      extra_stopwords: []       # extra words ignored by nightly topic grouping
      db_path: $HERMES_HOME/memory/ham_v2.db
      embed_model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
      prefetch_top_k: 4
      prefetch_min_match: 0.50  # injection gate on query-relatedness (vec+bm25)
      extract_enabled: true
      extract_provider: ""      # empty = auxiliary 'compression' task model
      extract_model: ""
      extract_reasoning_effort: ""
      extract_allow_fallback: false   # effective where the host has per-call fallback control
      capture_user_ids: []      # automatic capture only for these gateway user ids;
                                # empty = every session. Recall stays shared.
      alias_expansion: false    # LLM search-aliases for new facts (see CHANGELOG 2.2.0)
      planner_enabled: false    # LLM writes 1-3 recall queries before each turn (opt-in)
      planner_provider: ""      # empty = extract_provider
      planner_model: ""         # empty = extract_model
      planner_timeout: 6.0      # seconds, clamped to 7.0 (host abandons prefetch at 8 s)
      cards_enabled: false      # inject <=1 nightly topic card before the facts (opt-in)
      cards_path: ""            # empty = <db dir>/ham_cards.db (sidecar written by the nightly job)
      cards_min_hits: 2         # distinct recalled facts that must belong to the card
      cards_max_chars: 1400     # rendered card budget
      review_provider: ""       # nightly review; empty = extract_provider
      review_model: ""          # empty = extract_model
      review_reasoning_effort: ""  # empty = extract_reasoning_effort
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from agent.memory_provider import MemoryProvider

from .store import HamStore, DEFAULT_EMBED_MODEL
from . import extract as _extract
from . import cards as _cards
from . import prompts as _prompts

logger = logging.getLogger(__name__)

_PLUGIN_KEY = "ham"

# Prefetch query construction. Chat messages are often short and anaphoric
# ("delete it", "what about that one?") — the message alone is a useless
# retrieval key, but the previous turn names the topic. Long messages carry
# their own topic and are used as-is.
MIN_QUERY_CHARS = 15
SHORT_QUERY_CHARS = 80
CONTEXT_SNIPPET_CHARS = 300
MAX_QUERY_CHARS = 900

# How many recent turns' injected facts to suppress from re-injection.
DEDUP_TURNS = 3

# Completed turns kept per session until the next extraction (oldest dropped).
MAX_BUFFERED_TURNS = 200


def build_prefetch_query(message: str, prev_user: str = "", prev_asst: str = "") -> str:
    """Retrieval key for a turn: the message, topic-anchored when it's short.

    Returns "" when there is nothing searchable (trivial message, no context).
    """
    message = (message or "").strip()
    if len(message) >= SHORT_QUERY_CHARS:
        return message[:MAX_QUERY_CHARS]
    context = " ".join(
        s.strip()[:CONTEXT_SNIPPET_CHARS]
        for s in (prev_user, prev_asst) if s and s.strip()
    )
    query = (context + " " + message).strip() if context else message
    if len(query) < MIN_QUERY_CHARS:
        return ""
    return query[:MAX_QUERY_CHARS]


# -- query planner (opt-in, planner_enabled) ---------------------------------------
# A cheap LLM call (reasoning off) turns the new message plus the previous turn
# into 1-3 topic queries; each is recalled with the normal gate and the lists are
# merged round-robin. In a blind evaluation on 44 conversation turns, helpful
# injected facts rose from 17 to 49. Every failure falls back to
# build_prefetch_query, i.e. the planner-off path. The instruction text is
# prompts.PLANNER.

PLANNER_PREV_USER_CHARS = 800
PLANNER_PREV_ASST_CHARS = 1500
PLANNER_MESSAGE_CHARS = 4000
PLANNER_MAX_QUERIES = 3
PLANNER_QUERY_CHARS = 300
PLANNER_DEFAULT_TIMEOUT = 6.0
# The host MemoryManager abandons an external provider's prefetch after 8 s
# (agent/memory_manager.py _EXTERNAL_PREFETCH_TIMEOUT_S) and injects nothing, so
# the planner deadline must leave room for the fallback search inside that cap.
PLANNER_MAX_TIMEOUT = 7.0
PLANNER_MIN_TIMEOUT = 0.5
# An abandoned (timed-out) planner call keeps running on its daemon thread until
# the client timeout; while it does, later turns skip the planner (fallback).
PLANNER_MAX_INFLIGHT = 1


_fold = _prompts.fold


def ack_words(extra: Any = None) -> frozenset:
    """prompts.ACK_WORDS plus the ``ack_words`` config list (folded)."""
    if not extra:
        return _prompts.ACK_WORDS
    if isinstance(extra, str):
        extra = [extra]
    try:
        words = {w for item in extra for w in re.findall(r"\w+", _fold(str(item)))}
    except TypeError:
        logger.warning("HAM: plugins.ham.ack_words must be a list of words; ignored")
        return _prompts.ACK_WORDS
    return _prompts.ACK_WORDS | frozenset(words)


def is_ack_message(message: str, words: frozenset = _prompts.ACK_WORDS) -> bool:
    """True when the message is only acknowledgement words, emoji or punctuation."""
    return all(w in words for w in re.findall(r"\w+", _fold(message)))


# Session context for a person not on ``capture_user_ids``: recall and explicit
# writes work, automatic capture does not.
NOT_LISTED_CONTEXT = "not_owner"


def capture_user_ids(value: Any) -> Optional[frozenset]:
    """The ``capture_user_ids`` setting as a set of id strings; None when it is off.

    Accepts a list, or a single id as a string or an integer (a string may hold
    several ids separated by commas or spaces). Empty means off. An unusable
    value keeps the restriction on with nobody listed, so a typo never widens
    automatic capture.
    """
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        items: List[Any] = [value]
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
    elif not value:
        return None
    else:
        logger.warning("HAM: plugins.ham.capture_user_ids must be a list of user ids; "
                       "automatic capture is off for every session until it is fixed")
        return frozenset()
    ids: Set[str] = set()
    unusable = False
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (str, int)):
            unusable = True
            continue
        ids.update(part for part in re.split(r"[\s,]+", str(item)) if part)
    if unusable:
        logger.warning("HAM: plugins.ham.capture_user_ids entries must be ids (strings or "
                       "integers); entries of another type match nobody")
    if not ids and not unusable:
        return None
    return frozenset(ids)


def build_planner_payload(message: str, prev_user: str = "", prev_asst: str = "") -> str:
    return (
        "Previous user message:\n" + (prev_user or "")[:PLANNER_PREV_USER_CHARS]
        + "\n\nPrevious assistant reply:\n" + (prev_asst or "")[:PLANNER_PREV_ASST_CHARS]
        + "\n\nNew user message:\n" + (message or "")[:PLANNER_MESSAGE_CHARS]
    )


def parse_planner_queries(text: str) -> Optional[List[str]]:
    """Queries from planner output; None when the output is not the expected JSON."""
    obj = _extract._parse_json(text or "")
    if not obj or not isinstance(obj.get("queries"), list):
        return None
    out: List[str] = []
    seen: Set[str] = set()
    for item in obj["queries"]:
        if not isinstance(item, str):
            continue
        q = " ".join(item.split())[:PLANNER_QUERY_CHARS]
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
        if len(out) >= PLANNER_MAX_QUERIES:
            break
    return out


def merge_round_robin(lists: List[List[Dict[str, Any]]], k: int) -> List[Dict[str, Any]]:
    """Rank 1 of every list (in query order), then rank 2, ...; first copy of an id wins."""
    out: List[Dict[str, Any]] = []
    seen: Set[int] = set()
    for rank in range(max((len(lst) for lst in lists), default=0)):
        for lst in lists:
            if rank < len(lst) and lst[rank]["id"] not in seen:
                seen.add(lst[rank]["id"])
                out.append(lst[rank])
                if len(out) >= k:
                    return out
    return out


def _planner_timeout(value: Any) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        return PLANNER_DEFAULT_TIMEOUT
    if timeout != timeout:  # NaN
        return PLANNER_DEFAULT_TIMEOUT
    return min(max(timeout, PLANNER_MIN_TIMEOUT), PLANNER_MAX_TIMEOUT)


def planner_llm_caller(provider: str = "", model: str = "", timeout: float = PLANNER_DEFAULT_TIMEOUT):
    """(instructions, payload) -> text via the host auxiliary client, reasoning off."""
    def _call(instructions: str, payload: str) -> str:
        response = _extract.call_host_llm(
            task=None if provider else "compression",
            provider=provider or None,
            model=model or None,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": payload},
            ],
            temperature=0.1,
            max_tokens=600,
            timeout=timeout,
            extra_body={"response_format": {"type": "json_object"}},
            reasoning_config={"enabled": False},
            allow_fallback=False,
        )
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError):
            return ""
        if isinstance(content, list):
            content = "".join(
                p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")
                for p in content
            )
        return content or ""
    return _call


HAM_TOOL_SCHEMA = {
    "name": "ham_memory",
    "description": (
        "Long-term local memory (HAM). Relevant facts are auto-injected each "
        "turn as <memory-context>; use this tool for anything beyond that.\n"
        "• recall — search memory explicitly (before answering questions about "
        "the user's past decisions/preferences, check here first).\n"
        "• remember — store a durable fact NOW (the user asked you to remember "
        "something, or the always-injected MEMORY.md is full and rejected a write).\n"
        "• forget — mark a fact as no longer true (keeps history, use the id "
        "shown in recall results).\n"
        "• status — store statistics.\n"
        "Do NOT store task progress, secrets, or procedures (procedures → skills)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["recall", "remember", "forget", "status"]},
            "query": {"type": "string", "description": "Search query (recall)."},
            "text": {"type": "string", "description": "Fact text (remember)."},
            "kind": {"type": "string",
                     "enum": ["user_pref", "project", "infra", "decision", "note"],
                     "description": "Fact kind (remember)."},
            "importance": {"type": "number", "description": "0..1 (remember), default 0.6."},
            "fact_id": {"type": "integer", "description": "Fact id (forget)."},
            "reason": {"type": "string", "description": "Why it's no longer true (forget)."},
            "top_k": {"type": "integer", "description": "Max results (recall), default 6."},
            "include_superseded": {"type": "boolean",
                                    "description": "Include outdated facts (recall) — history questions."},
        },
        "required": ["action"],
    },
}


def _load_plugin_config() -> dict:
    try:
        from hermes_cli.config import load_config, cfg_get
        config = load_config() or {}
        return cfg_get(config, "plugins", _PLUGIN_KEY, default={}) or {}
    except Exception:
        return {}


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1", "yes", "on"):
            return True
        if normalized in ("false", "0", "no", "off"):
            return False
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    return default


_SENSITIVE_METADATA_KEY_PARTS = (
    "password", "secret", "token", "api_key", "apikey", "authorization",
    "cookie", "credential", "private_key", "access_key",
)
_AUTH_VALUE_RE = re.compile(
    r"(?i)\b((?:authorization\s*[:=]\s*)?(?:bearer|basic))"
    r"\s+[A-Za-z0-9._~+/=-]+"
)
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api[_-]?key|access[_-]?key|token|password|secret|credential)=)"
    r"[^&#\s]+"
)
_INLINE_SECRET_RE = re.compile(
    r"(?i)\b((?:api[_-]?key|access[_-]?key|token|password|secret|cookie|credential)"
    r"\s*[:=]\s*)[^\s,;&]+"
)


def _redact_metadata_text(value: str) -> str:
    value = _AUTH_VALUE_RE.sub(r"\1 [REDACTED]", value)
    value = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", value)
    return _INLINE_SECRET_RE.sub(r"\1[REDACTED]", value)


def _safe_mirror_metadata(value: Any, *, key: str = "") -> Any:
    """Keep JSON data while redacting credential-shaped metadata keys."""
    key_normalized = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
    if any(part in key_normalized for part in _SENSITIVE_METADATA_KEY_PARTS):
        return "[REDACTED]"
    if isinstance(value, str):
        return _redact_metadata_text(value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, dict):
        return {
            str(k): _safe_mirror_metadata(v, key=str(k))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_safe_mirror_metadata(item, key=key) for item in value]
    return None


class HamMemoryProvider(MemoryProvider):
    def __init__(self, config: Optional[dict] = None):
        self._config = config if config is not None else _load_plugin_config()
        self._store: Optional[HamStore] = None
        self._session_id = ""
        self._agent_context = "primary"
        self._turn_buffer: Dict[str, List[Tuple[str, str]]] = {}
        self._buffer_lock = threading.Lock()
        # sid -> (query, block, injected_ids, ts)
        self._prefetch_cache: Dict[str, Tuple[str, str, List[int], float]] = {}
        # sid -> deque of per-turn injected id sets; union is suppressed.
        self._injected_recent: Dict[str, deque] = {}
        self._extracted_sessions: set = set()

        # Every LLM instruction, rendered once from owner_name / assistant_name
        # / prompts overrides (see prompts.py).
        self._prompts = _prompts.resolve_prompts(self._config)
        self._ack_words = ack_words(self._config.get("ack_words"))
        # None = everyone's sessions are captured (the default).
        self._capture_only = capture_user_ids(self._config.get("capture_user_ids"))
        # sid -> last (user, assistant) turn of a session that is not captured;
        # recall context only, never journaled or extracted.
        self._context_turn: Dict[str, Tuple[str, str]] = {}

        self._top_k = int(self._config.get("prefetch_top_k", 4))
        # 0.50 from the labeled bench: max-recall plateau ends at 0.45, junk
        # on should-be-quiet turns halves between 0.45 and 0.50.
        self._min_match = float(self._config.get("prefetch_min_match", 0.50))
        self._extract_enabled = _as_bool(self._config.get("extract_enabled"), True)
        self._alias_expansion = _as_bool(self._config.get("alias_expansion"), False)
        self._extract_provider = str(self._config.get("extract_provider", "") or "")
        self._extract_model = str(self._config.get("extract_model", "") or "")
        self._extract_reasoning_effort = str(
            self._config.get("extract_reasoning_effort", "") or ""
        )
        self._extract_allow_fallback = _as_bool(
            self._config.get("extract_allow_fallback"), False
        )
        self._planner_enabled = _as_bool(self._config.get("planner_enabled"), False)
        self._planner_provider = (
            str(self._config.get("planner_provider", "") or "") or self._extract_provider
        )
        self._planner_model = (
            str(self._config.get("planner_model", "") or "") or self._extract_model
        )
        self._planner_timeout = _planner_timeout(
            self._config.get("planner_timeout", PLANNER_DEFAULT_TIMEOUT)
        )
        # (instructions, payload) -> text; tests inject a fake.
        self._planner_caller = planner_llm_caller(
            self._planner_provider, self._planner_model, self._planner_timeout
        )
        self._planner_lock = threading.Lock()
        self._planner_inflight = 0
        # Nightly topic cards (opt-in). Reply time only reads the sidecar.
        self._cards_enabled = _as_bool(self._config.get("cards_enabled"), False)
        self._cards_index: Optional[_cards.CardIndex] = None
        self._cards_recent: Dict[str, deque] = {}
        self._last_recall_info: Dict[str, Any] = {}

    # -- identity / lifecycle -------------------------------------------------

    @property
    def name(self) -> str:
        return "ham"

    def is_available(self) -> bool:
        return True  # SQLite always works; embeddings are optional at runtime

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [
            {"key": "owner_name", "description": "Who the agent works for, as named in HAM's LLM prompts (empty = 'the user')", "default": ""},
            {"key": "assistant_name", "description": "The agent's name in HAM's LLM prompts (empty = 'the assistant')", "default": ""},
            {"key": "db_path", "description": "SQLite database path",
             "default": "$HERMES_HOME/memory/ham_v2.db"},
            {"key": "embed_model", "description": "fastembed model (local)",
             "default": DEFAULT_EMBED_MODEL},
            {"key": "prefetch_top_k", "description": "Facts injected per turn", "default": "4"},
            {"key": "prefetch_min_match", "description": "Min query-relatedness (vec+bm25) to inject a fact", "default": "0.50"},
            {"key": "extract_enabled", "description": "LLM fact extraction at session end",
             "default": "true", "choices": ["true", "false"]},
            {"key": "alias_expansion", "description": "LLM search-alias expansion for new facts (opt-in)",
             "default": "false", "choices": ["true", "false"]},
            {"key": "extract_provider", "description": "Extraction LLM provider (empty = auxiliary compression model)", "default": ""},
            {"key": "extract_model", "description": "Extraction LLM model", "default": ""},
            {"key": "extract_reasoning_effort", "description": "Extraction reasoning effort", "default": ""},
            {"key": "extract_allow_fallback", "description": "Allow extraction to use a different provider/model (only on hosts with per-call fallback control)", "default": "false", "choices": ["true", "false"]},
            {"key": "capture_user_ids", "description": "Automatic capture only for these gateway user ids, comma-separated (empty = every session; the CLI has no user id). Recall stays shared with everyone", "default": ""},
            {"key": "planner_enabled", "description": "LLM query planner: 1-3 recall queries per turn (opt-in; falls back to the plain query on any failure)", "default": "false", "choices": ["true", "false"]},
            {"key": "planner_provider", "description": "Planner LLM provider (empty = extract_provider)", "default": ""},
            {"key": "planner_model", "description": "Planner LLM model (empty = extract_model)", "default": ""},
            {"key": "planner_timeout", "description": "Planner deadline in seconds (max 7; host drops prefetch at 8)", "default": "6.0"},
            {"key": "cards_enabled", "description": "Inject at most one nightly topic card before recalled facts (opt-in; needs the nightly review job)", "default": "false", "choices": ["true", "false"]},
            {"key": "cards_path", "description": "Topic-card sidecar DB (empty = ham_cards.db next to db_path)", "default": ""},
            {"key": "cards_min_hits", "description": "Recalled facts that must belong to a card before it is injected", "default": "2"},
            {"key": "cards_max_chars", "description": "Rendered topic-card budget in characters", "default": "1400"},
            {"key": "review_provider", "description": "Nightly review LLM provider (empty = extract_provider)", "default": ""},
            {"key": "review_model", "description": "Nightly review LLM model (empty = extract_model)", "default": ""},
            {"key": "review_reasoning_effort", "description": "Nightly review reasoning effort (empty = extract_reasoning_effort)", "default": ""},
        ]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        try:
            import yaml
            config_path = Path(hermes_home) / "config.yaml"
            existing = {}
            if config_path.exists():
                with open(config_path, encoding="utf-8-sig") as f:
                    existing = yaml.safe_load(f) or {}
            existing.setdefault("plugins", {})[_PLUGIN_KEY] = values
            with open(config_path, "w", encoding="utf-8") as f:
                yaml.dump(existing, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            logger.warning("HAM save_config failed: %s", e)

    def _resolve_db_path(self, hermes_home: str) -> Path:
        raw = str(self._config.get("db_path") or "")
        if raw:
            raw = raw.replace("$HERMES_HOME", hermes_home).replace("${HERMES_HOME}", hermes_home)
            return Path(raw).expanduser()
        return Path(hermes_home) / "memory" / "ham_v2.db"

    def initialize(self, session_id: str, **kwargs) -> None:
        hermes_home = kwargs.get("hermes_home") or str(Path.home() / ".hermes")
        self._session_id = session_id or ""
        self._agent_context = kwargs.get("agent_context", "primary")
        # Hosts that do not pass agent_context for the memory-flush helper
        # still name it as the platform; its transcript is not a conversation.
        if self._agent_context == "primary" and kwargs.get("platform") == "flush":
            self._agent_context = "flush"
        # capture_user_ids: automatic capture only for the listed people. A
        # session without a user id (the CLI, for example) is not listed.
        only = self._capture_only
        if only is not None and self._agent_context == "primary":
            ids = {str(kwargs.get(key) or "").strip() for key in ("user_id", "user_id_alt")}
            if not (ids - {""}) & only:
                self._agent_context = NOT_LISTED_CONTEXT
                logger.info("HAM: automatic capture off for this session "
                            "(user not in plugins.ham.capture_user_ids)")
        embed_model = str(self._config.get("embed_model") or DEFAULT_EMBED_MODEL)
        db_path = self._resolve_db_path(hermes_home)
        self._store = HamStore(db_path, embed_model=embed_model)
        if self._cards_enabled:
            raw = str(self._config.get("cards_path") or "")
            raw = raw.replace("$HERMES_HOME", hermes_home).replace("${HERMES_HOME}", hermes_home)
            try:
                min_hits = max(1, int(self._config.get("cards_min_hits", _cards.DEFAULT_MIN_HITS)))
                max_chars = max(200, int(self._config.get("cards_max_chars", _cards.DEFAULT_MAX_CHARS)))
            except (TypeError, ValueError):
                min_hits, max_chars = _cards.DEFAULT_MIN_HITS, _cards.DEFAULT_MAX_CHARS
            self._cards_index = _cards.CardIndex(
                Path(raw).expanduser() if raw else db_path.parent / "ham_cards.db",
                max_chars=max_chars, min_hits=min_hits)
        # Warm the embedder off the critical path — first model load can take
        # seconds; prefetch degrades to BM25 until it's ready.
        threading.Thread(
            target=self._store.embedder.warm, daemon=True, name="ham-embed-warm"
        ).start()

    def shutdown(self) -> None:
        if self._store is not None:
            self._store.close()
        self._store = None

    def backup_paths(self) -> List[str]:
        return []  # DB lives inside HERMES_HOME; `hermes backup` already covers it

    # -- system prompt ---------------------------------------------------------

    def system_prompt_block(self) -> str:
        if not self._store:
            return ""
        try:
            s = self._store.stats()
        except Exception:
            return ""
        return (
            f"# HAM Memory\n"
            f"Local long-term memory active ({s['active']} facts). Relevant facts are "
            f"auto-injected each turn as <memory-context>. For explicit lookups or "
            f"storing durable facts use the ham_memory tool."
            + ("" if self._agent_context == NOT_LISTED_CONTEXT else
               " Facts are also extracted automatically when the session ends.")
        )

    # -- read path ---------------------------------------------------------------

    def _search_query_for(self, sid: str, message: str) -> str:
        prev_u, prev_a = self._prev_turn(sid)
        return build_prefetch_query(message, prev_u, prev_a)

    def _prev_turn(self, sid: str) -> Tuple[str, str]:
        # Last completed (user, assistant) pair buffered by sync_turn; empty on
        # a session's first turn, after a restart, and after extraction cleared it.
        # A session that is not captured keeps only that last pair, for recall.
        with self._buffer_lock:
            buf = self._turn_buffer.get(sid)
            if buf:
                return buf[-1]
            return self._context_turn.get(sid, ("", ""))

    def _recent_injected(self, sid: str) -> Set[int]:
        turns = self._injected_recent.get(sid)
        return set().union(*turns) if turns else set()

    def _gated_search(self, query: str, exclude: Set[int]) -> List[Dict[str, Any]]:
        return [
            r for r in self._store.search(query, top_k=self._top_k + len(exclude))
            if r["match_score"] >= self._min_match and r["id"] not in exclude
        ][: self._top_k]

    def _plan_queries(self, payload: str) -> Tuple[Optional[List[str]], str]:
        """Planner call under a hard deadline. Returns (queries, status); never raises."""
        with self._planner_lock:
            if self._planner_inflight >= PLANNER_MAX_INFLIGHT:
                return None, "busy"
            self._planner_inflight += 1
        box: Dict[str, Any] = {}
        done = threading.Event()
        caller = self._planner_caller
        instructions = self._prompts["planner"]

        def _run() -> None:
            try:
                box["text"] = caller(instructions, payload)
            except BaseException as e:  # noqa: BLE001 — reported as a status, never raised
                box["error"] = type(e).__name__
            finally:
                with self._planner_lock:
                    self._planner_inflight -= 1
                done.set()

        try:
            # copy_context: the auxiliary client resolves profile-scoped
            # credentials from context, same as the host's prefetch thread.
            ctx = contextvars.copy_context()
            threading.Thread(
                target=ctx.run, args=(_run,), daemon=True, name="ham-planner"
            ).start()
        except Exception as e:
            with self._planner_lock:
                self._planner_inflight -= 1
            return None, "error:" + type(e).__name__
        if not done.wait(self._planner_timeout):
            return None, "timeout"
        if "error" in box:
            return None, "error:" + box["error"]
        queries = parse_planner_queries(box.get("text", ""))
        if queries is None:
            return None, "bad_json"
        if not queries:
            return None, "empty_queries"
        return queries, "used"

    def _planner_results(self, message: str, prev_u: str, prev_a: str,
                         exclude: Set[int], info: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """Planner-driven recall, or None to use the planner-off path."""
        if is_ack_message(message, self._ack_words):
            info["planner"] = "skipped:ack"
            return None
        t0 = time.monotonic()
        try:
            queries, status = self._plan_queries(
                build_planner_payload(message, prev_u, prev_a))
            info["planner_ms"] = int((time.monotonic() - t0) * 1000)
            if queries is None:
                info["planner"] = "fallback:" + status
                return None
            info["queries"] = len(queries)
            lists = [self._gated_search(q, exclude) for q in queries]
            info["lists"] = [[r["id"] for r in lst] for lst in lists]
            merged = merge_round_robin(lists, self._top_k)
        except Exception as e:
            info["planner_ms"] = int((time.monotonic() - t0) * 1000)
            info["planner"] = "fallback:error:" + type(e).__name__
            return None
        if not merged:
            info["planner"] = "fallback:no_hits"
            return None
        info["planner"] = "used"
        return merged

    def _recall_block(self, sid: str, message: str, *,
                      use_planner: bool = False) -> Tuple[str, List[int]]:
        if not self._store:
            return "", []
        prev_u, prev_a = self._prev_turn(sid)
        query = build_prefetch_query(message, prev_u, prev_a)
        if not query:
            return "", []
        exclude = self._recent_injected(sid)
        results = None
        info: Dict[str, Any] = {"planner": "", "planner_ms": 0, "queries": 0}
        if use_planner:
            t0 = time.monotonic()
            results = self._planner_results(message, prev_u, prev_a, exclude, info)
            if results is None:
                info.pop("lists", None)
                results = self._gated_search(query, exclude)
            card = self._card_block(sid, info.get("lists") or [[r["id"] for r in results]], info)
            # Diagnostics only — never message or query text.
            logger.info(
                "HAM prefetch: planner=%s queries=%d planner_ms=%d facts=%s card=%s total_ms=%d",
                info["planner"], info["queries"], info["planner_ms"],
                [r["id"] for r in results], info.get("card"), int((time.monotonic() - t0) * 1000),
            )
        else:
            results = self._gated_search(query, exclude)
            card = self._card_block(sid, [[r["id"] for r in results]], info)
        self._last_recall_info = info
        if not results:
            return "", []
        lines = ["## HAM recall (long-term memory)"]
        for r in results:
            age = time.strftime("%Y-%m", time.localtime(r["updated_at"]))
            lines.append(f"- (#{r['id']}, {r['kind']}, {age}) {r['text']}")
        if card:
            lines = [card, ""] + lines
        return "\n".join(lines), [r["id"] for r in results]

    def _card_block(self, sid: str, lists: List[List[int]], info: Dict[str, Any]) -> str:
        """At most one nightly topic card voted for by this turn's recall lists; "" when off."""
        if self._cards_index is None or not any(lists):
            return ""
        t0 = time.monotonic()
        try:
            recent = set().union(*self._cards_recent.get(sid, [])) if self._cards_recent.get(sid) else set()
            picked = self._cards_index.select(lists, exclude=recent)
        except Exception as e:  # sidecar missing/corrupt: facts only
            info["card"] = "error:" + type(e).__name__
            return ""
        finally:
            info["card_ms"] = int((time.monotonic() - t0) * 1000)
        self._cards_recent.setdefault(sid, deque(maxlen=DEDUP_TURNS)).append(
            {picked[0]} if picked else set())
        if not picked:
            return ""
        info["card"] = picked[0]
        return picked[1]

    def _record_injected(self, sid: str, ids: List[int]) -> None:
        # Facts already in the model's context from the last few turns are
        # not re-injected; a turn without recall still advances the window.
        self._injected_recent.setdefault(sid, deque(maxlen=DEDUP_TURNS)).append(set(ids))

    def _planner_active(self) -> bool:
        # Conversations, captured or not (the planner only improves recall);
        # cron/subagent/flush keep the plain query.
        return self._planner_enabled and self._agent_context in ("primary", NOT_LISTED_CONTEXT)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        sid = session_id or self._session_id
        cached = self._prefetch_cache.pop(sid, None)
        if cached and cached[0] == query and time.time() - cached[3] < 600:
            self._record_injected(sid, cached[2])
            return cached[1]
        try:
            block, ids = self._recall_block(sid, query, use_planner=self._planner_active())
            self._record_injected(sid, ids)
            return block
        except Exception as e:
            logger.debug("HAM prefetch failed: %s", e)
            return ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        # Called on the manager's background worker — compute now, cache for
        # the next prefetch() so the foreground path is a dict lookup.
        # The host queues the turn that just ended, so the cache only hits when
        # the next message repeats it verbatim. With the planner on, skip it:
        # a hit would silently serve a planner-less block.
        if self._planner_active():
            return
        sid = session_id or self._session_id
        try:
            block, ids = self._recall_block(sid, query)
            self._prefetch_cache[sid] = (query, block, ids, time.time())
        except Exception as e:
            logger.debug("HAM queue_prefetch failed: %s", e)

    # -- write path -----------------------------------------------------------

    def sync_turn(self, user_content: str, assistant_content: str, *,
                  session_id: str = "", messages: Optional[List[Dict[str, Any]]] = None) -> None:
        sid = session_id or self._session_id
        turn = ((user_content or "")[:2000], (assistant_content or "")[:2000])
        if self._agent_context == NOT_LISTED_CONTEXT:
            # Not captured (capture_user_ids); keep only the last turn in memory
            # so a short follow-up still gets its topic for recall.
            with self._buffer_lock:
                self._context_turn[sid] = turn
            return
        if self._agent_context != "primary":
            return  # never learn user facts from cron/subagent transcripts
        with self._buffer_lock:
            buf = self._turn_buffer.setdefault(sid, [])
            buf.append(turn)
            if len(buf) > MAX_BUFFERED_TURNS:
                del buf[: len(buf) - MAX_BUFFERED_TURNS]

    def _restore_turns(self, sid: str, taken: List[Tuple[str, str]]) -> None:
        """Put a taken batch back in front of whatever was appended meanwhile."""
        if not taken:
            return
        with self._buffer_lock:
            buf = taken + self._turn_buffer.get(sid, [])
            del buf[: max(0, len(buf) - MAX_BUFFERED_TURNS)]
            self._turn_buffer[sid] = buf

    def _claim_extraction(
        self,
        sid: str,
        messages: Optional[List[Dict[str, Any]]] = None,
        *,
        clear: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Durably journal and lease an extraction before any async handoff."""
        if not self._store or not self._extract_enabled or self._agent_context != "primary":
            return None, {"ran": False, "skipped_reason": "disabled or non-primary context"}
        # Take exactly the batch that will be journaled. A turn that sync_turn
        # appends from now on starts a fresh buffer and waits for the next
        # extraction; it is never dropped together with this batch.
        with self._buffer_lock:
            if clear:
                taken = self._turn_buffer.pop(sid, None) or []
            else:
                taken = []
            turns = taken or list(self._turn_buffer.get(sid, []))
        # With capture_user_ids on, the host transcript of a shared thread can
        # hold other people's turns; only the turns buffered here are used.
        if not turns and messages and self._capture_only is None:
            turns = _extract.turns_from_messages(messages)
        if not turns:
            return None, {"ran": False, "skipped_reason": "no turns"}

        # Persist the input before the network call. The hash identifies one
        # exact session chunk and survives gateway/process restarts.
        marker_payload = json.dumps(
            turns, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        marker = hashlib.sha256(
            sid.encode("utf-8") + b"\0" + marker_payload
        ).hexdigest()
        if marker in self._extracted_sessions:
            self._restore_turns(sid, taken)
            return None, {"ran": False, "skipped_reason": "already extracted"}
        try:
            self._store.enqueue_extraction(marker, sid, turns)
        except BaseException:
            # Not journaled: the batch goes back in front of later appends.
            self._restore_turns(sid, taken)
            raise
        item = self._store.claim_pending_extraction(marker)
        if not item:
            return None, {"ran": False, "skipped_reason": "already pending or processing"}
        return item, {}

    def _run_extraction(self, sid: str, messages: Optional[List[Dict[str, Any]]] = None,
                        *, clear: bool = True) -> Dict[str, Any]:
        item, skipped = self._claim_extraction(sid, messages, clear=clear)
        if not item:
            return skipped
        return self._process_pending_extraction(item)

    def _extract_caller(self):
        return _extract.default_llm_caller(
            self._extract_provider,
            self._extract_model,
            self._extract_reasoning_effort,
            self._extract_allow_fallback,
        )

    def _process_pending_extraction(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if not self._store:
            return {"ran": False, "skipped_reason": "store unavailable"}
        marker = str(item.get("marker") or "")
        sid = str(item.get("session_id") or "")
        turns = [tuple(turn) for turn in item.get("turns") or []]
        report = _extract.extract_and_reconcile(
            self._store, turns, session_id=sid, llm_caller=self._extract_caller(),
            expand_new=self._alias_expansion,
            instructions=self._prompts["extract"],
            alias_instructions=self._prompts["alias"],
        )
        skipped = str(report.get("skipped_reason") or "")
        completed = bool(report.get("ran")) and not skipped.startswith("error:")
        terminal_skip = skipped.startswith("too few turns") or skipped == "digest too short"
        if completed or terminal_skip:
            self._store.complete_extraction(marker)
            self._extracted_sessions.add(marker)
        else:
            self._store.fail_extraction(marker, skipped or "extraction did not complete")
        return report

    def _replay_pending_extractions(self, limit: int = 10) -> Dict[str, int]:
        if not self._store or not self._extract_enabled or self._agent_context != "primary":
            return {"processed": 0, "completed": 0, "failed": 0}
        return _extract.replay_pending_extractions(
            self._store,
            llm_caller=self._extract_caller(),
            limit=limit,
            expand_new=self._alias_expansion,
            instructions=self._prompts["extract"],
            alias_instructions=self._prompts["alias"],
        )

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        self._run_extraction(self._session_id, messages)

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        # Turns about to be compressed away are our last chance to learn from
        # them verbatim. Extract now; the compressor keeps its own summary.
        self._run_extraction(self._session_id, messages, clear=True)
        return ""

    def on_session_switch(self, new_session_id: str, *, parent_session_id: str = "",
                          reset: bool = False, rewound: bool = False, **kwargs) -> None:
        old_sid = self._session_id
        if reset and old_sid:
            # /reset or /new — journal synchronously before handing the network
            # call to a daemon thread. A process exit can delay replay, but it
            # can no longer lose the unpersisted turn buffer.
            item, _ = self._claim_extraction(old_sid)
            if item:
                threading.Thread(
                    target=self._process_pending_extraction, args=(item,), daemon=True,
                    name="ham-extract-reset",
                ).start()
            with self._buffer_lock:
                self._context_turn.pop(old_sid, None)
        elif old_sid and old_sid != new_session_id:
            # Logical continuation (/branch, compression) — carry the buffer over.
            with self._buffer_lock:
                buf = self._turn_buffer.pop(old_sid, None)
                if buf:
                    self._turn_buffer.setdefault(new_session_id, []).extend(buf)
                last = self._context_turn.pop(old_sid, None)
                if last:
                    self._context_turn[new_session_id] = last
        if rewound:
            with self._buffer_lock:
                self._turn_buffer.pop(new_session_id, None)
                self._context_turn.pop(new_session_id, None)
            self._injected_recent.pop(new_session_id, None)
        if old_sid and old_sid != new_session_id:
            self._injected_recent.pop(old_sid, None)
        self._session_id = new_session_id

    def on_memory_write(self, action: str, target: str, content: str,
                        metadata: Optional[Dict[str, Any]] = None) -> None:
        """Mirror built-in MEMORY.md/USER.md adds so curated facts are searchable.

        Not limited by ``capture_user_ids``: the built-in memory tool is an
        explicit agent action (like ``ham_memory`` remember), and its text is
        already stored and injected by the built-in memory itself.
        """
        if not self._store or action not in ("add", "replace") or not content:
            return
        try:
            kind = "user_pref" if target == "user" else "note"
            safe_meta = _safe_mirror_metadata(metadata or {})
            if not isinstance(safe_meta, dict):
                safe_meta = {}
            # Lifecycle fields are canonical; untrusted metadata cannot spoof them.
            safe_meta["target"] = target
            safe_meta["action"] = action
            self._store.add_fact(
                content.strip(), kind=kind, importance=0.8, source="builtin",
                session_id=self._session_id, meta=safe_meta,
            )
        except Exception as e:
            logger.debug("HAM on_memory_write mirror failed: %s", e)

    # -- tools ------------------------------------------------------------------

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [HAM_TOOL_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if tool_name != "ham_memory":
            return json.dumps({"error": f"unknown tool {tool_name}"})
        if not self._store:
            return json.dumps({"error": "HAM store not initialized"})
        try:
            action = args.get("action")
            if action == "recall":
                query = (args.get("query") or "").strip()
                if not query:
                    return json.dumps({"error": "recall requires 'query'"})
                results = self._store.search(
                    query,
                    top_k=int(args.get("top_k") or 6),
                    include_superseded=bool(args.get("include_superseded")),
                    include_episodes=True,
                )
                out = [
                    {"id": r["id"], "kind": r["kind"], "status": r["status"],
                     "text": r["text"], "score": r["score"],
                     "updated": time.strftime("%Y-%m-%d", time.localtime(r["updated_at"])),
                     **({"session_id": r["session_id"]} if r["kind"] == "episode" and r["session_id"] else {})}
                    for r in results
                ]
                hint = ("For full transcripts of an episode use session_search "
                        "with its session_id.") if any(r["kind"] == "episode" for r in results) else ""
                return json.dumps({"results": out, "count": len(out), "hint": hint},
                                  ensure_ascii=False)

            if action == "remember":
                text = (args.get("text") or "").strip()
                if not text:
                    return json.dumps({"error": "remember requires 'text'"})
                fid = self._store.add_fact(
                    text,
                    kind=args.get("kind") or "note",
                    importance=float(args.get("importance") or 0.6),
                    source="agent_tool",
                    session_id=self._session_id,
                )
                return json.dumps({"stored": True, "fact_id": fid})

            if action == "forget":
                fid = args.get("fact_id")
                if fid is None:
                    return json.dumps({"error": "forget requires 'fact_id'"})
                ok = self._store.invalidate(int(fid), reason=args.get("reason") or "")
                return json.dumps({"forgotten": ok, "fact_id": int(fid),
                                   "note": "kept as superseded history" if ok else "not found"})

            if action == "status":
                return json.dumps(self._store.stats(), ensure_ascii=False)

            return json.dumps({"error": f"unknown action {action}"})
        except Exception as e:
            logger.warning("ham_memory tool error: %s", e, exc_info=True)
            return json.dumps({"error": str(e)})


def register(ctx) -> None:
    ctx.register_memory_provider(HamMemoryProvider())
