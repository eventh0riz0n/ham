"""End-to-end run of scripts/ham-nightly-review.py against a fake host.

The Hermes config loader and the auxiliary LLM client are stand-ins; the HAM
database, the card sidecar, the backup and the lock file are real files in a
temporary HERMES_HOME.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import re
import sqlite3
import sys
import types
from types import SimpleNamespace

import pytest

from test_planner import PLUGIN_DIR, FakeEmbedder, ham

SCRIPT = PLUGIN_DIR / "scripts" / "ham-nightly-review.py"


def _fake_call_llm(**kwargs):
    """One card per topic; an 'owner' contradiction, plus an 'auto' duplicate
    while the topic still has all six facts (i.e. on the first night only)."""
    active = kwargs["messages"][1]["content"].split("\nEarlier, invalidated versions")[0]
    ids = [int(x) for x in re.findall(r"^\[#(\d+)\]", active, re.M)]
    housekeeping = [{"type": "contradiction", "replace": [ids[-2]], "keep": [ids[-1]],
                     "touches_decision": True, "confidence": "high", "reason": "newer decision"}]
    if len(ids) == 6:
        housekeeping.append({"type": "duplicate", "replace": [ids[0]], "keep": [ids[1]],
                             "confidence": "high", "reason": "same content"})
    body = {"title": "Topic", "keywords": ["x"], "state": [f"state [#{ids[-1]}]"],
            "decisions": [], "changes": [], "open": [], "contradictions": [],
            "housekeeping": housekeeping}
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body)))], usage=None)


@pytest.fixture
def nightly(monkeypatch, tmp_path):
    """Returns run(*argv) -> exit code, with HERMES_HOME = tmp_path."""
    from agent import auxiliary_client

    cfg = {"embed_model": "fake", "owner_name": "Alex"}
    config_mod = types.ModuleType("hermes_cli.config")
    config_mod.load_config = lambda: {"plugins": {"ham": cfg}}

    def cfg_get(config, *keys, default=None):
        for key in keys:
            if not isinstance(config, dict) or key not in config:
                return default
            config = config[key]
        return config

    config_mod.cfg_get = cfg_get
    package = types.ModuleType("hermes_cli")
    package.config = config_mod
    monkeypatch.setitem(sys.modules, "hermes_cli", package)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", config_mod)
    monkeypatch.setattr(auxiliary_client, "call_llm", _fake_call_llm)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HAM_PLUGIN_DIR", str(PLUGIN_DIR))
    monkeypatch.delenv("HAM_REVIEW_BACKUPS", raising=False)

    spec = importlib.util.spec_from_file_location("ham_nightly_review_e2e", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), *argv])
        return mod.main()

    yield run
    for name in [n for n in sys.modules if n.startswith("_ham_nightly")]:
        del sys.modules[name]


def _seed(tmp_path):
    db = tmp_path / "memory" / "ham_v2.db"
    store = ham.HamStore(db, embed_model="fake")
    store.embedder = FakeEmbedder()
    for word in ("alpha", "bravo", "backup"):
        for i in range(6):
            store.add_fact(f"{word} {word} agreement number {i} {word}", kind="project")
    store.close()
    return db


def _statuses(db):
    con = sqlite3.connect(str(db))
    try:
        return dict(con.execute("SELECT status, COUNT(*) FROM facts GROUP BY status"))
    finally:
        con.close()


def test_nightly_script_builds_cards_applies_auto_and_reports_owner_items(nightly, tmp_path, capsys):
    db = _seed(tmp_path)
    today = str(dt.date.today().weekday())

    assert nightly("--apply-auto", "--digest-weekday", today) == 0
    out = capsys.readouterr().out

    side = tmp_path / "memory" / "ham_cards.db"
    assert side.exists() and (tmp_path / "memory" / "ham_cards.db.lock").exists()
    con = sqlite3.connect(str(side))
    built = con.execute("SELECT COUNT(*) FROM cards WHERE status='active' AND body_json != ''").fetchone()[0]
    con.close()
    assert built == 3
    # 'auto' duplicates were superseded after a backup; history is kept.
    assert _statuses(db) == {"active": 15, "superseded": 3}
    backups = list((tmp_path / "backups" / "ham-nightly-review").glob("ham_v2-*.db"))
    assert len(backups) == 1 and _statuses(backups[0]) == {"active": 18}
    # 'owner' items are only listed, once.
    assert "3 item(s) need your decision" in out and "nothing was changed" in out

    # Second night: the three changed cards are rebuilt, nothing new to apply or report.
    assert nightly("--apply-auto", "--digest-weekday", today) == 0
    assert capsys.readouterr().out == ""
    assert _statuses(db) == {"active": 15, "superseded": 3}
    assert len(list((tmp_path / "backups" / "ham-nightly-review").glob("*.db"))) == 1


def test_nightly_script_dry_run_changes_nothing(nightly, tmp_path, capsys):
    db = _seed(tmp_path)
    before = db.read_bytes()
    not_today = str((dt.date.today().weekday() + 1) % 7)

    assert nightly("--dry-run", "--apply-auto", "--digest-weekday", not_today) == 0

    assert capsys.readouterr().out == ""
    assert db.read_bytes() == before
    assert not (tmp_path / "backups").exists()


def test_nightly_script_reports_a_missing_database(nightly, tmp_path, capsys):
    assert nightly() == 1
    assert "no HAM database" in capsys.readouterr().out
    assert not (tmp_path / "memory").exists()
