#!/usr/bin/env python3
"""HAM nightly review — topic cards + housekeeping. Not scheduled by the plugin.

Silent on success. One review LLM call per new or changed topic:
  1. topic cards: regenerate only cards whose facts changed (sidecar
     ham_cards.db; the HAM DB is opened read-only for this step);
  2. housekeeping proposals from the same calls (duplicate / contradiction /
     outdated / noise; the only action is supersede, history kept);
  3. --apply-auto: apply the 'auto' route through HamStore after a verified
     SQLite backup (at most --apply-limit items per night);
  4. on --digest-weekday (default 6 = Sunday) print a short list of items that
     touch the owner's decisions/preferences ('owner' route), each item once.

Exit 0 and no output = nothing to report. Any output is meant for the
scheduler's delivery (e.g. a Hermes no-agent cron job). Run it with the Python
of your Hermes installation (needs agent.auxiliary_client and numpy). Runs are
serialized per card sidecar with a lock file next to it.

  ham-nightly-review.py [--max-calls 40] [--apply-auto] [--apply-limit 25]
                        [--digest-weekday 6] [--dry-run]

Environment:
  HERMES_HOME         default ~/.hermes
  HAM_PLUGIN_DIR      default $HERMES_HOME/plugins/ham
  HERMES_AGENT_DIR    Hermes source dir, if `agent` is not importable as-is
                      (default $HERMES_HOME/hermes-agent)
  HAM_REVIEW_BACKUPS  backup dir for --apply-auto
                      (default $HERMES_HOME/backups/ham-nightly-review)

Configuration (plugins.ham): review_provider / review_model /
review_reasoning_effort (empty = the extraction settings), owner_name,
assistant_name, prompts.review, extra_stopwords, db_path, cards_path.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

HERMES_HOME = Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes"))
PLUGIN = Path(os.environ.get("HAM_PLUGIN_DIR", HERMES_HOME / "plugins" / "ham"))
BACKUPS = Path(os.environ.get("HAM_REVIEW_BACKUPS", HERMES_HOME / "backups" / "ham-nightly-review"))
DIGEST_MAX_ITEMS = 10


def _ensure_host_path() -> None:
    """A bare scheduler run may lack the Hermes source on sys.path."""
    try:
        import agent  # noqa: F401
    except ImportError:
        sys.path.insert(0, os.environ.get("HERMES_AGENT_DIR") or str(HERMES_HOME / "hermes-agent"))


def _load_plugin():
    _ensure_host_path()
    pkg = "_ham_nightly"
    parent = importlib.machinery.ModuleSpec(pkg, None, is_package=True)
    parent.submodule_search_locations = []
    sys.modules.setdefault(pkg, importlib.util.module_from_spec(parent))
    spec = importlib.util.spec_from_file_location(pkg + ".ham", PLUGIN / "__init__.py",
                                                  submodule_search_locations=[str(PLUGIN)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg + ".ham"] = mod
    spec.loader.exec_module(mod)
    return mod


def _config() -> dict:
    from hermes_cli.config import cfg_get, load_config
    return cfg_get(load_config() or {}, "plugins", "ham", default={}) or {}


def _expand(raw: str) -> str:
    return raw.replace("${HERMES_HOME}", str(HERMES_HOME)).replace("$HERMES_HOME", str(HERMES_HOME))


def _paths(cfg: dict):
    db = Path(_expand(str(cfg.get("db_path") or "$HERMES_HOME/memory/ham_v2.db"))).expanduser()
    side = _expand(str(cfg.get("cards_path") or ""))
    return db, (Path(side).expanduser() if side else db.parent / "ham_cards.db")


def _review_route(cfg: dict):
    """(provider, model, effort): review_* settings, empty = extraction settings."""
    def pick(key: str) -> str:
        return str(cfg.get("review_" + key) or cfg.get("extract_" + key) or "")
    return pick("provider"), pick("model"), pick("reasoning_effort")


def _backup(db: Path) -> Path:
    BACKUPS.mkdir(parents=True, exist_ok=True)
    out = BACKUPS / f"ham_v2-{dt.datetime.now():%Y%m%d-%H%M%S}.db"
    src = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    dst = sqlite3.connect(out)
    src.backup(dst)
    ok = dst.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    dst.close()
    src.close()
    if not ok:
        raise RuntimeError("backup integrity_check failed")
    return out


def _key(item: dict) -> str:
    return hashlib.sha1(json.dumps([item["type"], sorted(item["replace"]), sorted(item["keep"])]).encode()).hexdigest()[:12]


def main() -> int:
    ap = argparse.ArgumentParser(description="HAM nightly review: topic cards and housekeeping.")
    ap.add_argument("--max-calls", type=int, default=40)
    ap.add_argument("--apply-auto", action="store_true")
    ap.add_argument("--apply-limit", type=int, default=25)
    ap.add_argument("--digest-weekday", type=int, default=6, help="0=Monday ... 6=Sunday")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    ham = _load_plugin()
    cfg = _config()
    db, side = _paths(cfg)
    if not db.exists():
        print(f"HAM nightly review: no HAM database at {db}; nothing to review.")
        return 1

    # One run per card sidecar (each Hermes home has its own).
    side.parent.mkdir(parents=True, exist_ok=True)
    with open(str(side) + ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("HAM nightly review: previous run still in progress; skipped.")
            return 0
        return _review(a, ham, cfg, db, side)


def _review(a, ham, cfg: dict, db: Path, side: Path) -> int:
    cards = ham._cards
    emb = str(cfg.get("embed_model") or ham.DEFAULT_EMBED_MODEL)
    provider, model, effort = _review_route(cfg)
    caller = cards.review_llm_caller(provider=provider, model=model, effort=effort)
    label = "/".join((provider or "compression-task", model or "task-default", effort or "task-default"))
    stats = cards.run_nightly(db, side, caller=None if a.dry_run else caller, emb_model=emb,
                              max_calls=a.max_calls, workers=4, dry_run=a.dry_run,
                              model_label=label, instructions=ham._prompts.render("review", cfg),
                              extra_stopwords=cfg.get("extra_stopwords") or (),
                              log=lambda *_: None)
    report = []
    if stats.get("calls") and stats.get("ok", 0) < stats["calls"]:
        report.append(f"HAM nightly review: {stats['calls'] - stats['ok']}/{stats['calls']} "
                      "review calls produced no card.")

    items = cards.housekeeping_items(side)
    cs = cards.CardStore(side)
    applied = set(cs.meta("hk_applied", []))
    reported = set(cs.meta("hk_reported", []))
    if a.apply_auto and not a.dry_run:
        todo = [it for it in items if it["route"] == "auto" and _key(it) not in applied][: a.apply_limit]
        if todo:
            backup = _backup(db)
            store = ham.HamStore(db, embed_model=emb)
            try:
                done = cards.apply_housekeeping(store, todo)
            finally:
                store.close()
            applied |= {_key(it) for it in todo}
            cs.set_meta("hk_applied", sorted(applied))
            cs.set_meta("hk_last_apply", {"at": int(time.time()), "backup": str(backup), **done})
    if dt.date.today().weekday() == a.digest_weekday:
        ask = [it for it in items if it["route"] == "owner" and _key(it) not in reported]
        if ask:
            shown = ask[:DIGEST_MAX_ITEMS]
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            report.append(f"HAM memory review: {len(ask)} item(s) need your decision "
                          f"(showing {len(shown)}; nothing was changed):")
            for it in shown:
                old = [con.execute("select text from facts where id=?", (r,)).fetchone() for r in it["replace"]]
                new = [con.execute("select text from facts where id=?", (k,)).fetchone() for k in it["keep"]]
                report.append(f"- #{', #'.join(map(str, it['replace']))} -> #{', #'.join(map(str, it['keep']))}: "
                              f"{it['reason'][:160]}")
                if old and old[0] and new and new[0]:
                    report.append(f"  old: {old[0][0][:140]}\n  new: {new[0][0][:140]}")
            con.close()
            report.append('Reply "replace" or "keep" with the numbers; without a reply nothing changes.')
            reported |= {_key(it) for it in shown}
            cs.set_meta("hk_reported", sorted(reported))
    cs.close()
    if report:
        print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
