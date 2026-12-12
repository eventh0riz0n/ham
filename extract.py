"""HAM write path — end-of-session fact extraction and reconciliation.

One LLM call per session boundary (session end, pre-compress, /reset):
the model sees the conversation digest plus the nearest existing facts
and emits explicit operations (add / update / supersede / noop), Mem0-style.
Reconciling against existing facts at write time is what keeps the store
deduplicated and contradiction-free — retrieval never has to arbitrate
between five stale variants of the same fact.

All operations are non-destructive: supersede keeps the old row queryable.
The instruction texts live in prompts.py (customizable from config).
"""

from __future__ import annotations

import inspect
import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from .store import HamStore, FACT_KINDS
from . import prompts as _prompts

logger = logging.getLogger(__name__)

MAX_DIGEST_CHARS = 14000
MAX_OPS = 10
MAX_FACT_CHARS = 400
MAX_EPISODE_CHARS = 600
CANDIDATE_WINDOW_CHARS = 1500
MIN_TURNS = 2

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["add", "update", "supersede", "noop"]},
                    "id": {"type": ["integer", "null"]},
                    "text": {"type": ["string", "null"]},
                    "kind": {"type": ["string", "null"],
                             "enum": list(FACT_KINDS) + [None]},
                    "importance": {"type": ["number", "null"]},
                },
                "required": ["op"],
            },
        },
        "session_summary": {"type": ["string", "null"]},
    },
    "required": ["operations"],
}


def build_digest(turns: List[Tuple[str, str]], max_chars: int = MAX_DIGEST_CHARS) -> str:
    """Flatten buffered (user, assistant) turns into a bounded digest.

    Keeps the head and tail of the session when over budget — openings carry
    intent, endings carry conclusions; the middle is usually tool churn.
    """
    parts = []
    for user, assistant in turns:
        u = (user or "").strip()
        a = (assistant or "").strip()
        if u:
            parts.append(f"USER: {u[:2000]}")
        if a:
            parts.append(f"ASSISTANT: {a[:2000]}")
    digest = "\n".join(parts)
    if len(digest) <= max_chars:
        return digest
    head = digest[: max_chars // 3]
    tail = digest[-(max_chars - len(head) - 30):]
    return head + "\n[... truncated ...]\n" + tail


def turns_from_messages(messages: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Fallback when no turn buffer exists: pair user/assistant text messages."""
    turns: List[Tuple[str, str]] = []
    pending_user: Optional[str] = None
    for m in messages or []:
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(
                p.get("text", "") for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        if not isinstance(content, str) or not content.strip():
            continue
        if role == "user":
            pending_user = content
        elif role == "assistant":
            turns.append((pending_user or "", content))
            pending_user = None
    if pending_user:
        turns.append((pending_user, ""))
    return turns


_FENCE_RE = re.compile(r"```(?:json)?\s*(.+?)```", re.DOTALL)


def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    return _parse_json_reply(text)[0]


def _parse_json_reply(text: Any) -> Tuple[Optional[Dict[str, Any]], str]:
    """(object, "") or (None, category) for a model reply.

    The category names why the reply is unusable without quoting it; replies
    are built from conversation and memory content and must not reach logs.
    """
    if not isinstance(text, str):
        return None, "not_text"
    if not text.strip():
        return None, "empty_reply"
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1)
    text = text.strip()
    # Tolerate leading prose before the JSON object.
    start = text.find("{")
    if start > 0:
        text = text[start:]
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None, "not_json"
    if not isinstance(obj, dict):
        return None, "not_json_object"
    return obj, ""


def host_fallback_control() -> bool:
    """True when the host's auxiliary client accepts ``allow_fallback``."""
    try:
        from agent.auxiliary_client import call_llm
        return "allow_fallback" in inspect.signature(call_llm).parameters
    except Exception:
        return False


def call_host_llm(*, allow_fallback: bool = False, **kwargs: Any) -> Any:
    """Call the host's auxiliary LLM client.

    ``allow_fallback`` (may the host switch to another provider/model?) is
    passed only to hosts whose client has that parameter. Elsewhere the
    host's own fallback policy applies and HAM cannot change it.
    """
    from agent.auxiliary_client import call_llm
    if host_fallback_control():
        kwargs["allow_fallback"] = allow_fallback
    return call_llm(**kwargs)


def default_llm_caller(
    provider: str = "",
    model: str = "",
    reasoning_effort: str = "",
    allow_fallback: bool = False,
) -> Callable[[str, str], str]:
    """Build a caller backed by the host's auxiliary LLM client.

    Uses the 'compression' auxiliary task config by default; plugin config may
    pin provider/model/reasoning. Where the host supports it, fallback to
    another provider is disabled by default so durable writes cannot silently
    come from a different model (see call_host_llm). The host is imported
    lazily — this module must stay importable outside the agent.
    """
    def _call(instructions: str, payload: str) -> str:
        reasoning = (
            {"enabled": True, "effort": reasoning_effort}
            if reasoning_effort else None
        )
        logger.info(
            "HAM extraction route: provider=%s model=%s reasoning=%s fallback=%s",
            provider or "compression-task",
            model or "task-default",
            reasoning_effort or "task-default",
            ("enabled" if allow_fallback else "disabled")
            if host_fallback_control() else "host-default",
        )
        response = call_host_llm(
            task=None if provider else "compression",
            provider=provider or None,
            model=model or None,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": payload},
            ],
            temperature=0.1,
            max_tokens=1400,
            timeout=90,
            extra_body={"response_format": {"type": "json_object"}},
            reasoning_config=reasoning,
            allow_fallback=allow_fallback,
        )
        try:
            content = response.choices[0].message.content
            if isinstance(content, list):
                content = "".join(
                    p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")
                    for p in content
                )
            return content or ""
        except (AttributeError, IndexError):
            return ""
    return _call


MAX_ALIASES_PER_FACT = 8
ALIAS_BATCH = 25


def expand_aliases(
    store: HamStore,
    fact_ids: Optional[List[int]] = None,
    *,
    llm_caller: Optional[Callable[[str, str], str]] = None,
    instructions: Optional[str] = None,
) -> Dict[str, Any]:
    """Doc2query-style expansion: attach LLM-generated search aliases.

    With `fact_ids` expands exactly those facts; without, backfills active
    facts that have no aliases yet. `instructions` defaults to the rendered
    'alias' prompt. Returns a report dict (never raises).
    """
    report = {"expanded": 0, "failed_batches": 0}
    try:
        if fact_ids:
            rows = [f for fid in fact_ids if (f := store.get(int(fid)))]
            targets = [{"id": f["id"], "text": f["text"]} for f in rows
                       if f["kind"] != "episode"]
        else:
            targets = store.facts_missing_aliases()
        if not targets:
            return report
        caller = llm_caller or default_llm_caller()
        instructions = instructions or _prompts.render("alias")
        for i in range(0, len(targets), ALIAS_BATCH):
            chunk = targets[i:i + ALIAS_BATCH]
            payload = "\n".join(f"[{t['id']}] {t['text']}" for t in chunk)
            parsed = _parse_json(caller(instructions, payload))
            aliases = (parsed or {}).get("aliases")
            if not isinstance(aliases, dict):
                report["failed_batches"] += 1
                logger.warning("HAM alias expansion: unparseable batch output")
                continue
            valid_ids = {t["id"] for t in chunk}
            for key, terms in aliases.items():
                try:
                    fid = int(key)
                except (TypeError, ValueError):
                    continue
                if fid not in valid_ids or not isinstance(terms, list):
                    continue
                terms = [str(t)[:60] for t in terms[:MAX_ALIASES_PER_FACT]]
                if store.set_aliases(fid, terms):
                    report["expanded"] += 1
        logger.info("HAM alias expansion: expanded=%d failed_batches=%d",
                    report["expanded"], report["failed_batches"])
        return report
    except Exception as e:
        logger.warning("HAM alias expansion failed (non-fatal): %s", e, exc_info=True)
        report["error"] = str(e)
        return report


def _candidate_search_windows(
    digest: str,
    window_chars: int = CANDIDATE_WINDOW_CHARS,
) -> List[str]:
    """Return bounded head/middle/tail queries without duplicate windows."""
    digest = (digest or "").strip()
    if not digest:
        return []
    window_chars = max(200, int(window_chars))
    if len(digest) <= window_chars:
        return [digest]
    starts = (
        0,
        max(0, (len(digest) - window_chars) // 2),
        max(0, len(digest) - window_chars),
    )
    windows: List[str] = []
    for start in starts:
        window = digest[start:start + window_chars].strip()
        if window and window not in windows:
            windows.append(window)
    return windows


def _merge_candidate_hits(
    hit_groups: List[List[Dict[str, Any]]],
    limit: int,
) -> List[Dict[str, Any]]:
    """RRF-merge window hits; ties favor later conclusion-bearing windows."""
    merged: Dict[int, Dict[str, Any]] = {}
    for window_index, hits in enumerate(hit_groups):
        for rank, hit in enumerate(hits):
            try:
                fact_id = int(hit["id"])
            except (KeyError, TypeError, ValueError):
                continue
            entry = merged.setdefault(
                fact_id,
                {"fact": hit, "rrf": 0.0, "last_window": window_index},
            )
            entry["rrf"] += 1.0 / (60 + rank + 1)
            entry["last_window"] = max(entry["last_window"], window_index)
    ranked = sorted(
        merged.values(),
        key=lambda item: (item["rrf"], item["last_window"]),
        reverse=True,
    )
    return [item["fact"] for item in ranked[:max(1, int(limit))]]


def extract_and_reconcile(
    store: HamStore,
    turns: List[Tuple[str, str]],
    *,
    session_id: str = "",
    llm_caller: Optional[Callable[[str, str], str]] = None,
    candidate_facts: int = 20,
    expand_new: bool = False,
    instructions: Optional[str] = None,
    alias_instructions: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one extraction pass. Returns a report dict (never raises).

    `instructions` / `alias_instructions` default to the rendered 'extract'
    and 'alias' prompts (see prompts.py).
    """
    report = {"ran": False, "ops_applied": 0, "added": [], "updated": [],
              "superseded": [], "episode": None, "rejected": [],
              "skipped_reason": ""}
    try:
        if len(turns) < MIN_TURNS:
            report["skipped_reason"] = f"too few turns ({len(turns)})"
            return report

        digest = build_digest(turns)
        if len(digest) < 200:
            report["skipped_reason"] = "digest too short"
            return report

        # Candidate facts: search head, middle, and conclusion-bearing tail.
        candidate_facts = max(1, min(int(candidate_facts), 50))
        hit_groups = [
            store.search(
                window,
                top_k=candidate_facts,
                touch=False,
                include_episodes=False,
            )
            for window in _candidate_search_windows(digest)
        ]
        candidates = _merge_candidate_hits(hit_groups, candidate_facts)
        cand_block = "\n".join(
            f"[{c['id']}] ({c['kind']}) {c['text']}" for c in candidates
        ) or "(no existing facts matched)"
        known_ids = {c["id"] for c in candidates}

        payload = (
            "(A) EXISTING FACTS:\n" + cand_block +
            "\n\n(B) CONVERSATION DIGEST:\n" + digest
        )

        caller = llm_caller or default_llm_caller()
        raw = caller(instructions or _prompts.render("extract"), payload)
        parsed, category = _parse_json_reply(raw)
        if not parsed:
            report["skipped_reason"] = "unparseable LLM output"
            # Category and length only, never the reply text.
            logger.warning(
                "HAM extraction: unparseable model reply (category=%s, length=%d)",
                category or "empty_object", len(raw) if isinstance(raw, str) else 0,
            )
            return report

        report["ran"] = True
        ops = parsed.get("operations") or []
        for op in ops[:MAX_OPS]:
            if not isinstance(op, dict):
                continue
            action = op.get("op")
            text = (op.get("text") or "").strip()
            if action in ("add", "update", "supersede") and len(text) > MAX_FACT_CHARS:
                reason = f"text length {len(text)} exceeds limit {MAX_FACT_CHARS}"
                report["rejected"].append({"op": action, "reason": reason})
                logger.warning("HAM extraction rejected %s operation: %s", action, reason)
                continue

            raw_kind = op.get("kind")
            kind = raw_kind if raw_kind in FACT_KINDS else None
            raw_importance = op.get("importance")
            try:
                imp = (
                    max(0.0, min(1.0, float(raw_importance)))
                    if raw_importance is not None else None
                )
            except (TypeError, ValueError):
                imp = None

            if action == "add" and text:
                fid = store.add_fact(
                    text,
                    kind=kind or "note",
                    importance=imp if imp is not None else 0.6,
                    source="extraction",
                    session_id=session_id,
                )
                report["added"].append(fid)
                report["ops_applied"] += 1
            elif action == "update" and text and op.get("id") in known_ids:
                if store.update_fact(int(op["id"]), text, importance=imp):
                    report["updated"].append(int(op["id"]))
                    report["ops_applied"] += 1
            elif action == "supersede" and text and op.get("id") in known_ids:
                nid = store.supersede(
                    int(op["id"]),
                    text,
                    kind=kind,
                    importance=imp,
                    source="extraction",
                    session_id=session_id,
                )
                if nid:
                    report["superseded"].append({"old": int(op["id"]), "new": nid})
                    report["ops_applied"] += 1
            # noop / unknown ids / empty text -> ignored by design

        # Opt-in (plugins.ham.alias_expansion): benchmarked neutral on a small
        # store — windowed prefetch queries already supply the topic vocabulary
        # aliases would add.
        if expand_new:
            new_ids = report["added"] + report["updated"] + \
                [s["new"] for s in report["superseded"]]
            if new_ids:
                expand_aliases(store, new_ids, llm_caller=caller,
                               instructions=alias_instructions)

        summary = (parsed.get("session_summary") or "").strip()
        if len(summary) > MAX_EPISODE_CHARS:
            reason = f"text length {len(summary)} exceeds limit {MAX_EPISODE_CHARS}"
            report["rejected"].append({"op": "episode", "reason": reason})
            logger.warning("HAM extraction rejected episode: %s", reason)
        elif summary and len(summary) > 20:
            report["episode"] = store.upsert_episode(
                summary,
                importance=0.4,
                source="session_summary",
                session_id=session_id,
                meta={"deep_recall": "session_search", "session_id": session_id},
            )

        logger.info(
            "HAM extraction: session=%s ops=%d added=%d updated=%d superseded=%d episode=%s",
            session_id, report["ops_applied"], len(report["added"]),
            len(report["updated"]), len(report["superseded"]), report["episode"],
        )
        return report
    except Exception as e:
        logger.warning("HAM extraction failed (non-fatal): %s", e, exc_info=True)
        report["skipped_reason"] = f"error: {e}"
        return report


def replay_pending_extractions(
    store: HamStore,
    *,
    llm_caller: Optional[Callable[[str, str], str]] = None,
    limit: int = 10,
    expand_new: bool = False,
    include_changes: bool = False,
    instructions: Optional[str] = None,
    alias_instructions: Optional[str] = None,
) -> Dict[str, Any]:
    """Replay leased journal entries and retain every failed input.

    With `include_changes` the result attests the exact fact ids each
    completed entry added, updated, superseded, or used as its episode.
    """
    result: Dict[str, Any] = {"processed": 0, "completed": 0, "failed": 0}
    if include_changes:
        result["changes"] = []
    batch_limit = max(0, min(int(limit), 100))
    if batch_limit == 0:
        return result
    caller = llm_caller or default_llm_caller()
    batch = store.pending_extractions(limit=batch_limit)
    for queued in batch:
        item = store.claim_pending_extraction(str(queued.get("marker") or ""))
        if not item:
            continue
        result["processed"] += 1
        marker = str(item.get("marker") or "")
        session_id = str(item.get("session_id") or "")
        turns = [tuple(turn) for turn in item.get("turns") or []]
        report = extract_and_reconcile(
            store,
            turns,
            session_id=session_id,
            llm_caller=caller,
            expand_new=expand_new,
            instructions=instructions,
            alias_instructions=alias_instructions,
        )
        skipped = str(report.get("skipped_reason") or "")
        completed = bool(report.get("ran")) and not skipped.startswith("error:")
        terminal_skip = skipped.startswith("too few turns") or skipped == "digest too short"
        if completed or terminal_skip:
            store.complete_extraction(marker)
            result["completed"] += 1
            if include_changes and completed:
                result["changes"].append({
                    "marker": marker,
                    "session_id": session_id,
                    "added": [int(value) for value in report.get("added") or []],
                    "updated": [int(value) for value in report.get("updated") or []],
                    "superseded": [
                        {"old": int(value["old"]), "new": int(value["new"])}
                        for value in report.get("superseded") or []
                    ],
                    "episode": (
                        int(report["episode"])
                        if report.get("episode") is not None
                        else None
                    ),
                })
        else:
            store.fail_extraction(marker, skipped or "extraction did not complete")
            result["failed"] += 1
    return result
