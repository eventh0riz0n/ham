"""CLI commands for HAM status, recall, writes, replay, and maintenance.

Registered automatically while ``memory.provider: ham`` is active.
"""

from __future__ import annotations

import json
from pathlib import Path


def _plugin_config():
    try:
        from hermes_cli.config import load_config, cfg_get
        return cfg_get(load_config() or {}, "plugins", "ham", default={}) or {}
    except Exception:
        return {}


def _as_bool(value, default=False):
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


def _open_store():
    # Import store.py directly — the CLI registration path loads this module
    # under a synthetic package shell whose __init__.py never executed, so
    # `from . import <name-defined-in-__init__>` is not available here.
    from .store import HamStore, DEFAULT_EMBED_MODEL
    from hermes_constants import get_hermes_home

    hermes_home = str(get_hermes_home())
    cfg = _plugin_config()
    raw = str(cfg.get("db_path") or "")
    if raw:
        raw = raw.replace("$HERMES_HOME", hermes_home).replace("${HERMES_HOME}", hermes_home)
        db_path = Path(raw).expanduser()
    else:
        db_path = Path(hermes_home) / "memory" / "ham_v2.db"
    embed_model = str(cfg.get("embed_model") or DEFAULT_EMBED_MODEL)
    return HamStore(db_path, embed_model=embed_model)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def _health_payload(stats, min_coverage: float):
    threshold = max(0.0, min(100.0, float(min_coverage)))
    available = stats.get("embedder", {}).get("available") is True
    coverage = float(stats.get("embedding_coverage_pct", 0.0))
    issues = []
    if not available:
        issues.append("embedder_unavailable")
    if coverage < threshold:
        issues.append("embedding_coverage_below_threshold")
    if int(stats.get("pending_extractions", 0)) > 0:
        issues.append("pending_extractions")
    payload = dict(stats)
    payload.update({
        "healthy": not issues,
        "min_coverage_pct": threshold,
        "issues": issues,
    })
    return payload


def _extract_caller(cfg):
    from .extract import default_llm_caller
    return default_llm_caller(
        str(cfg.get("extract_provider") or ""),
        str(cfg.get("extract_model") or ""),
        str(cfg.get("extract_reasoning_effort") or ""),
        _as_bool(cfg.get("extract_allow_fallback"), False),
    )


def ham_command(args) -> int:
    sub = getattr(args, "ham_command", None)
    store = _open_store()
    try:
        if sub in (None, "status", "health"):
            threshold = getattr(args, "min_coverage", 95.0)
            payload = _health_payload(
                store.stats(probe_embedder=True), threshold)
            _print(payload)
            if sub == "health" or getattr(args, "strict", False):
                return 0 if payload["healthy"] else 2
            return 0
        if sub == "recall":
            results = store.search(
                " ".join(args.query),
                top_k=args.top_k,
                include_superseded=args.all,
                include_episodes=True,
                touch=False,
            )
            for r in results:
                flag = "" if r["status"] == "active" else " [SUPERSEDED]"
                print(f"#{r['id']} [match {r['match_score']} | score {r['score']}] ({r['kind']}){flag} {r['text']}")
            if not results:
                print("(no results)")
        elif sub == "remember":
            fid = store.add_fact(
                " ".join(args.text), kind=args.kind,
                importance=args.importance, source="cli",
            )
            print(f"stored fact #{fid}")
        elif sub == "forget":
            ok = store.invalidate(args.fact_id, reason=args.reason or "cli")
            print("forgotten (kept as history)" if ok else "fact not found")
        elif sub == "list":
            for r in store.list_facts(status="all" if args.all else "active",
                                      kind=args.kind, limit=args.limit):
                flag = "" if r["status"] == "active" else " [SUPERSEDED]"
                print(f"#{r['id']} ({r['kind']}, imp {r['importance']:.2f}){flag} {r['text'][:160]}")
        elif sub == "consolidate":
            _print(store.consolidate())
        elif sub == "reembed":
            result = store.reembed_missing(report=True)
            assert isinstance(result, dict)
            _print(result)
            if getattr(args, "strict", False) and result["status"] not in (
                    "completed", "nothing_to_do"):
                return 2
        elif sub == "replay-pending":
            from .extract import replay_pending_extractions
            from .prompts import resolve_prompts
            cfg = _plugin_config()
            prompts = resolve_prompts(cfg)
            result = replay_pending_extractions(
                store,
                llm_caller=_extract_caller(cfg),
                limit=args.limit,
                expand_new=_as_bool(cfg.get("alias_expansion"), False),
                include_changes=True,
                instructions=prompts["extract"],
                alias_instructions=prompts["alias"],
            )
            _print(result)
            if result["failed"]:
                return 2
        elif sub == "expand":
            from .extract import expand_aliases, default_llm_caller
            from .prompts import resolve_prompts
            _print(expand_aliases(store, llm_caller=default_llm_caller(),
                                  instructions=resolve_prompts(_plugin_config())["alias"]))
        else:
            print(f"Unknown ham command: {sub}")
            return 2
        return 0
    finally:
        store.close()


def register_cli(subparser) -> None:
    subs = subparser.add_subparsers(dest="ham_command")

    p = subs.add_parser("status", help="Store statistics and embedding health")
    p.add_argument("--strict", action="store_true",
                   help="Return non-zero if embedder or coverage is unhealthy")
    p.add_argument("--min-coverage", type=float, default=95.0,
                   help="Minimum active embedding coverage percent")

    p = subs.add_parser("health", help="Probe embedder and coverage; fail if unhealthy")
    p.add_argument("--min-coverage", type=float, default=95.0,
                   help="Minimum active embedding coverage percent")

    p = subs.add_parser("recall", help="Hybrid search over facts")
    p.add_argument("query", nargs="+")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--all", action="store_true", help="Include superseded facts")

    p = subs.add_parser("remember", help="Store a durable fact")
    p.add_argument("text", nargs="+")
    p.add_argument("--kind", default="note",
                   choices=["user_pref", "project", "infra", "decision", "note"])
    p.add_argument("--importance", type=float, default=0.6)

    p = subs.add_parser("forget", help="Mark a fact as no longer true")
    p.add_argument("fact_id", type=int)
    p.add_argument("--reason", default="")

    p = subs.add_parser("list", help="List facts")
    p.add_argument("--kind", default=None)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--all", action="store_true", help="Include superseded facts")

    subs.add_parser("consolidate", help="Weekly hygiene: dedup, decay, prune (no LLM)")
    p = subs.add_parser("reembed", help="Embed facts missing current-model vectors")
    p.add_argument("--strict", action="store_true",
                   help="Return non-zero if missing vectors remain")
    p = subs.add_parser("replay-pending", help="Retry durable failed extraction inputs")
    p.add_argument("--limit", type=int, default=10,
                   help="Maximum journal entries to process")
    subs.add_parser("expand", help="LLM-generate search aliases for facts lacking them")
