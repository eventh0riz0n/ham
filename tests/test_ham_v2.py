"""Tests for the HAM store, extraction, and provider lifecycle.

Run from the plugin directory; no Hermes installation, embedding model or
network is needed (see conftest.py):

    python -m pytest tests -q
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _load_plugin():
    """Load the plugin package the same way plugins/memory/__init__.py does."""
    name = "_hermes_user_memory.ham"
    if name in sys.modules:
        return sys.modules[name]
    import importlib.machinery
    parent_spec = importlib.machinery.ModuleSpec("_hermes_user_memory", None, is_package=True)
    parent_spec.submodule_search_locations = []
    parent = importlib.util.module_from_spec(parent_spec)
    sys.modules.setdefault("_hermes_user_memory", parent)
    spec = importlib.util.spec_from_file_location(
        name, str(PLUGIN_DIR / "__init__.py"),
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ham = _load_plugin()
store_mod = sys.modules["_hermes_user_memory.ham.store"]
extract_mod = sys.modules["_hermes_user_memory.ham.extract"]
cli_mod = __import__("_hermes_user_memory.ham.cli", fromlist=["cli"])


def test_invalid_boolean_config_fails_closed():
    assert ham._as_bool("definitely-not-a-boolean", False) is False
    assert cli_mod._as_bool("definitely-not-a-boolean", False) is False


def _requirement_lines(path):
    return [
        line.strip() for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_manifest_uses_memory_provider_dependency_key():
    import yaml

    manifest = yaml.safe_load((PLUGIN_DIR / "plugin.yaml").read_text())
    assert [r.split(">=")[0] for r in manifest["pip_dependencies"]] == [
        "fastembed", "numpy", "onnxruntime",
    ]
    assert "python_dependencies" not in manifest
    requirements = _requirement_lines(PLUGIN_DIR / "runtime-requirements.txt")
    assert requirements == manifest["pip_dependencies"]


def test_dependencies_are_bounded_ranges_that_admit_host_pins():
    # Hermes resolves plugin dependencies together with its own exact pins, so
    # an exact pin here made HAM uninstallable as soon as Hermes moved on.
    import yaml
    from packaging.requirements import Requirement

    manifest = yaml.safe_load((PLUGIN_DIR / "plugin.yaml").read_text())
    reqs = {Requirement(spec).name: Requirement(spec) for spec in manifest["pip_dependencies"]}
    for req in reqs.values():
        operators = {s.operator for s in req.specifier}
        assert "==" not in operators and "===" not in operators, str(req)
        assert ">=" in operators and "<" in operators, str(req)

    def admits(name, version):
        return reqs[name].specifier.contains(version)

    # The versions HAM 3.0.0 pinned, and the ones a current Hermes image ships.
    for name, version in [("fastembed", "0.8.0"), ("numpy", "2.5.4"), ("onnxruntime", "1.27.0"),
                          ("numpy", "2.5.5"), ("onnxruntime", "1.32.0"), ("fastembed", "0.8.1")]:
        assert admits(name, version), (name, version)
    # Capped on the major version; fastembed (0.x) on the minor, because a new
    # minor may change how the model embeds and desync stored vectors.
    for name, version in [("numpy", "3.0.0"), ("onnxruntime", "2.0.0"), ("fastembed", "0.9.0"),
                          ("numpy", "1.26.4"), ("fastembed", "0.7.4")]:
        assert not admits(name, version), (name, version)


def test_runtime_installer_is_self_contained_and_portable():
    checker = PLUGIN_DIR / "scripts" / "check-runtime.py"
    installer = (PLUGIN_DIR / "scripts" / "install-runtime-deps.sh").read_text()

    assert checker.is_file()
    assert not re.search(r"/(home|Users)/", installer)  # no hard-coded user paths
    assert 'CHECK_SCRIPT="${HAM_RUNTIME_CHECK:-$SCRIPT_DIR/check-runtime.py}"' in installer
    assert 'command -v uv' in installer
    # The embedding probe decides; versions are declared only in the
    # requirement files, never in a second list in the checker.
    assert not re.search(r"\d+\.\d+\.\d+", checker.read_text())


class FakeEmbedder:
    """Deterministic embedder: bag-of-words md5-bucket projection.

    md5, not the built-in hash() — string hashing is salted per process
    (PYTHONHASHSEED), which made similarity scores flap across runs and
    fail the prefetch threshold in CI. No model download.
    """

    model_name = "fake"

    def warm(self):
        return True

    def embed(self, texts):
        import hashlib
        import numpy as np
        out = []
        for t in texts:
            vec = np.zeros(64, dtype="float32")
            for w in t.lower().split():
                bucket = int(hashlib.md5(w.encode()).hexdigest(), 16) % 64
                vec[bucket] += 1.0
            n = np.linalg.norm(vec)
            out.append(list((vec / n) if n else vec))
        return out


class DeadEmbedder:
    model_name = "dead"

    def warm(self):
        return False

    def embed(self, texts):
        return None


@pytest.fixture
def store(tmp_path):
    s = store_mod.HamStore(tmp_path / "test.db", embed_model="fake")
    s.embedder = FakeEmbedder()
    yield s
    s.close()


# -- store ---------------------------------------------------------------------

def test_add_and_recall(store):
    store.add_fact("Alex prefers answers in plain English", kind="user_pref")
    store.add_fact("Orchid listens on port 8080", kind="infra")
    results = store.search("which port does Orchid use")
    assert results
    assert "8080" in results[0]["text"]


def test_exact_duplicate_is_touched_not_readded(store):
    a = store.add_fact("test fact about dedup", kind="note")
    b = store.add_fact("test fact about dedup", kind="note")
    assert a == b
    assert store.stats()["active"] == 1


def test_stats_report_active_embedding_coverage_and_health(store):
    store.add_fact("Fact with an embedding", kind="note")
    store.add_fact("Fact waiting for an embedding", kind="note", embed=False)

    stats = store.stats(probe_embedder=True)

    assert stats["schema_version"] == 3
    assert stats["active_embedded"] == 1
    assert stats["active_missing_embeddings"] == 1
    assert stats["embedding_coverage_pct"] == 50.0
    assert stats["embedder"]["available"] is True
    assert set(stats["embedder"]["dependencies"]) == {
        "fastembed", "numpy", "onnxruntime"
    }


def test_supersede_keeps_history(store):
    old = store.add_fact("Primary model is model-a 4.9", kind="infra")
    new = store.supersede(old, "Primary model is model-a 5.2", session_id="s1")
    assert new and new != old
    old_row = store.get(old)
    assert old_row["status"] == "superseded"
    assert old_row["superseded_by"] == new
    active = store.search("primary model model-a")
    assert all(r["id"] != old for r in active)
    with_history = store.search("primary model model-a", include_superseded=True)
    assert any(r["id"] == old for r in with_history)


def test_supersede_same_text_never_invalidates_its_own_row(store):
    fact_id = store.add_fact("Primary model is model-a 5.2", kind="infra")

    replacement = store.supersede(fact_id, "Primary model is model-a 5.2")

    assert replacement is None
    assert store.get(fact_id)["status"] == "active"
    assert store.get(fact_id)["superseded_by"] is None


def test_schema_migration_keeps_one_active_episode_per_session(tmp_path):
    db = tmp_path / "episode-migration.db"
    first = store_mod.HamStore(db, embed_model="fake")
    first.embedder = FakeEmbedder()
    first.conn.execute("DROP INDEX IF EXISTS idx_facts_active_episode_session")
    now = int(time.time())
    for idx, text in enumerate(("older summary", "newer summary")):
        first.conn.execute(
            """INSERT INTO facts(
                   text, kind, importance, status, created_at, updated_at,
                   source, session_id, meta
               ) VALUES (?, 'episode', 0.4, 'active', ?, ?, 'test', 'dup-session', '{}')""",
            (text, now + idx, now + idx),
        )
    first.conn.execute("DELETE FROM schema_version")
    first.conn.execute(
        "INSERT INTO schema_version(version, applied_at) VALUES (2, ?)", (now,))
    first.conn.commit()
    first.close()

    migrated = store_mod.HamStore(db, embed_model="fake")
    rows = migrated.conn.execute(
        """SELECT id, text, status, superseded_by FROM facts
           WHERE kind='episode' AND session_id='dup-session' ORDER BY id"""
    ).fetchall()
    indexes = {r[1] for r in migrated.conn.execute("PRAGMA index_list(facts)")}
    migrated.close()

    active = [r for r in rows if r["status"] == "active"]
    stale = [r for r in rows if r["status"] == "superseded"]
    assert len(active) == 1
    assert active[0]["text"] == "newer summary"
    assert len(stale) == 1
    assert stale[0]["superseded_by"] == active[0]["id"]
    assert "idx_facts_active_episode_session" in indexes


def test_reembed_report_distinguishes_unavailable_from_nothing_to_do(store):
    store.add_fact("Fact without a vector", embed=False)
    store.embedder = DeadEmbedder()

    unavailable = store.reembed_missing(report=True)
    assert unavailable["status"] == "embedder_unavailable"
    assert unavailable["missing_before"] == 1
    assert unavailable["embedded"] == 0

    store.embedder = FakeEmbedder()
    completed = store.reembed_missing(report=True)
    assert completed["status"] == "completed"
    nothing = store.reembed_missing(report=True)
    assert nothing["status"] == "nothing_to_do"


def test_invalidate(store):
    fid = store.add_fact("Library card renewal is due on 2030-03-01", kind="note")
    assert store.invalidate(fid, reason="certificate renewed")
    assert store.get(fid)["status"] == "superseded"


def test_list_pagination_has_a_stable_id_tiebreaker(store):
    ids = [store.add_fact(f"pagination fact {i}", embed=False) for i in range(4)]
    store.conn.execute(
        f"UPDATE facts SET updated_at=123456 WHERE id IN ({','.join('?' * len(ids))})",
        ids,
    )
    store.conn.commit()

    first_page = store.list_facts(limit=2, offset=0)
    second_page = store.list_facts(limit=2, offset=2)

    assert [fact["id"] for fact in first_page + second_page] == list(reversed(ids))


def test_bm25_only_when_embedder_dead(store):
    store.add_fact("Recipe box prototype lives in the recipe-box directory", kind="project")
    store.embedder = DeadEmbedder()
    results = store.search("recipe box prototype")
    assert results
    assert results[0]["score_parts"]["vector"] is None


def test_fts_ignores_diacritics(store):
    store.add_fact("Caf\u00e9 Z\u00fcrich opens its terrace in April", kind="note")
    store.embedder = DeadEmbedder()  # BM25 lane only
    # remove_diacritics 2: a query typed without diacritics still matches
    results = store.search("cafe zurich")
    assert results


def test_episode_excluded_from_default_search(store):
    store.add_fact("Session about the backup schedule configuration", kind="episode", session_id="sess_x")
    store.add_fact("The backup schedule is managed by the scheduler service", kind="infra")
    default = store.search("backup schedule configuration")
    assert all(r["kind"] != "episode" for r in default)
    with_eps = store.search("backup schedule configuration", include_episodes=True)
    assert any(r["kind"] == "episode" for r in with_eps)


def test_consolidate_dedups_near_duplicates(store):
    store.add_fact("Alex likes short answers in plain English", kind="user_pref")
    store.add_fact("Alex likes short answers in plain English always", kind="user_pref")
    report = store.consolidate(sim_threshold=0.8)
    assert report["merged"] == 1
    assert store.stats()["active"] == 1


def test_consolidate_prunes_old_superseded(store):
    old = store.add_fact("old fact", kind="note")
    store.invalidate(old)
    store.conn.execute(
        "UPDATE facts SET invalidated_at = ? WHERE id = ?",
        (int(time.time()) - 200 * 86400, old),
    )
    store.conn.commit()
    report = store.consolidate()
    assert report["pruned"] == 1
    assert store.get(old) is None


# -- extraction ------------------------------------------------------------------

def _turns():
    return [
        ("Remember that we are moving Orchid from port 8080 to port 8443",
         "Sure, noted - Orchid will listen on port 8443 from now on."),
        ("And I prefer reports to be formatted as tables",
         "OK, I will use tables in reports."),
    ]


def test_extraction_applies_operations(store):
    old = store.add_fact("Orchid listens on port 8080", kind="infra")

    def fake_llm(instructions, payload):
        assert "EXISTING FACTS" in payload and f"[{old}]" in payload
        return json.dumps({
            "operations": [
                {"op": "supersede", "id": old, "text": "Orchid listens on port 8443", "kind": "infra"},
                {"op": "add", "text": "Alex prefers reports formatted as tables",
                 "kind": "user_pref", "importance": 0.7},
                {"op": "noop"},
            ],
            "session_summary": "Orchid moved to port 8443; reports should be formatted as tables.",
        })

    report = extract_mod.extract_and_reconcile(
        store, _turns(), session_id="sess_1", llm_caller=fake_llm)
    assert report["ran"] and report["ops_applied"] == 2
    assert len(report["superseded"]) == 1 and len(report["added"]) == 1
    assert report["episode"] is not None
    top = store.search("Orchid port")
    assert "8443" in top[0]["text"]
    eps = store.list_facts(kind="episode")
    assert eps and eps[0]["session_id"] == "sess_1"


@pytest.mark.parametrize("llm_kind", [None, "not-a-kind"])
def test_extraction_supersede_inherits_missing_or_invalid_fields(store, llm_kind):
    old = store.add_fact(
        "Orchid listens on port 8080", kind="infra", importance=0.83)

    def fake_llm(instructions, payload):
        op = {"op": "supersede", "id": old,
              "text": "Orchid listens on port 8443"}
        if llm_kind is not None:
            op["kind"] = llm_kind
        return json.dumps({
            "operations": [
                op,
                {"op": "add", "text": "An unknown kind still becomes a note",
                 "kind": "not-a-kind"},
            ],
            "session_summary": None,
        })

    report = extract_mod.extract_and_reconcile(
        store, _turns(), session_id="inherit", llm_caller=fake_llm)
    replacement = store.get(report["superseded"][0]["new"])
    added = store.get(report["added"][0])

    assert replacement["kind"] == "infra"
    assert replacement["importance"] == pytest.approx(0.83)
    assert added["kind"] == "note"


def test_default_llm_caller_threads_reasoning_and_logs_route(monkeypatch, caplog):
    from agent import auxiliary_client

    captured = {}

    def fake_call_llm(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='{"operations": []}'))])

    monkeypatch.setattr(auxiliary_client, "call_llm", fake_call_llm)
    with caplog.at_level(logging.INFO, logger=extract_mod.__name__):
        caller = extract_mod.default_llm_caller(
            "provider-x", "model-y", "high")
        caller("instructions", "payload")

    assert captured["provider"] == "provider-x"
    assert captured["model"] == "model-y"
    assert captured["reasoning_config"] == {"enabled": True, "effort": "high"}
    assert "allow_fallback" not in captured  # only sent to hosts that take it (test_host_compat.py)
    assert "provider=provider-x" in caplog.text
    assert "model=model-y" in caplog.text
    assert "reasoning=high" in caplog.text


def test_candidate_lookup_uses_bounded_deduped_digest_windows(store, monkeypatch):
    queries = []

    def candidate(fid):
        return {"id": fid, "kind": "note", "text": f"candidate {fid}"}

    def fake_search(query, **kwargs):
        queries.append(query)
        if "HEAD_MARKER" in query:
            return [candidate(1), candidate(2)]
        if "TAIL_MARKER" in query:
            return [candidate(1), candidate(3)]
        return [candidate(1), candidate(4)]

    monkeypatch.setattr(store, "search", fake_search)
    seen = {}

    def fake_llm(instructions, payload):
        seen["payload"] = payload
        return json.dumps({"operations": [{"op": "noop"}],
                           "session_summary": None})

    turns = [
        ("HEAD_MARKER " + "h" * 1900, "m" * 1900),
        ("n" * 1900, "t" * 1880 + " TAIL_MARKER"),
    ]
    extract_mod.extract_and_reconcile(
        store, turns, llm_caller=fake_llm, candidate_facts=3)

    candidate_block = seen["payload"].split("(B) CONVERSATION DIGEST:", 1)[0]
    ids = re.findall(r"^\[(\d+)\]", candidate_block, re.MULTILINE)
    assert len(queries) >= 3
    assert "HEAD_MARKER" in queries[0]
    assert "TAIL_MARKER" in queries[-1]
    assert len(ids) <= 3
    assert len(ids) == len(set(ids))
    assert "3" in ids


def test_extraction_rejects_oversized_fact_instead_of_truncating(store, caplog):
    oversized = "x" * (extract_mod.MAX_FACT_CHARS + 1)

    def fake_llm(instructions, payload):
        return json.dumps({"operations": [
            {"op": "add", "text": oversized, "kind": "note"}],
            "session_summary": None})

    with caplog.at_level(logging.WARNING, logger=extract_mod.__name__):
        report = extract_mod.extract_and_reconcile(
            store, _turns(), session_id="oversized", llm_caller=fake_llm)

    assert report["ops_applied"] == 0
    assert not report["added"]
    assert store.stats()["active"] == 0
    assert any("exceeds" in item["reason"] for item in report["rejected"])
    assert "rejected" in caplog.text.lower()


def test_extraction_rejects_oversized_episode_instead_of_truncating(store, caplog):
    oversized = "s" * 601

    def fake_llm(instructions, payload):
        return json.dumps({"operations": [{"op": "noop"}],
                           "session_summary": oversized})

    with caplog.at_level(logging.WARNING, logger=extract_mod.__name__):
        report = extract_mod.extract_and_reconcile(
            store, _turns(), session_id="oversized-episode", llm_caller=fake_llm)

    assert report["episode"] is None
    assert store.stats()["active"] == 0
    assert any(item["op"] == "episode" and "exceeds" in item["reason"]
               for item in report["rejected"])
    assert "episode" in caplog.text.lower()


def test_episode_pointer_is_upserted_per_session_across_store_restart(tmp_path):
    db = tmp_path / "episodes.db"
    turns = _turns()

    first = store_mod.HamStore(db, embed_model="fake")
    first.embedder = FakeEmbedder()
    extract_mod.extract_and_reconcile(
        first, turns, session_id="stable-session",
        llm_caller=lambda i, p: json.dumps({
            "operations": [{"op": "noop"}],
            "session_summary": "First summary of a sufficiently long session.",
        }))
    first.close()

    restarted = store_mod.HamStore(db, embed_model="fake")
    restarted.embedder = FakeEmbedder()
    extract_mod.extract_and_reconcile(
        restarted, turns, session_id="stable-session",
        llm_caller=lambda i, p: json.dumps({
            "operations": [{"op": "noop"}],
            "session_summary": "Newer summary of the same sufficiently long session.",
        }))
    episodes = [f for f in restarted.list_facts(kind="episode", limit=10)
                if f["session_id"] == "stable-session"]
    restarted.close()

    assert len(episodes) == 1
    assert episodes[0]["text"].startswith("Newer summary")


def test_extraction_ignores_bogus_ops(store):
    def bad_llm(instructions, payload):
        return json.dumps({"operations": [
            {"op": "supersede", "id": 99999, "text": "hack"},   # unknown id
            {"op": "update", "id": None, "text": "x"},
            {"op": "add", "text": ""},                            # empty
            {"op": "delete", "text": "not an op"},
        ]})
    report = extract_mod.extract_and_reconcile(
        store, _turns(), session_id="s", llm_caller=bad_llm)
    assert report["ran"] and report["ops_applied"] == 0


def test_extraction_survives_unparseable_output(store):
    report = extract_mod.extract_and_reconcile(
        store, _turns(), session_id="s", llm_caller=lambda i, p: "sorry, no JSON here")
    assert not report["ran"] and "unparseable" in report["skipped_reason"]


def test_extraction_skips_short_sessions(store):
    report = extract_mod.extract_and_reconcile(
        store, [("hi", "hello")], session_id="s", llm_caller=None)
    assert not report["ran"]


def test_digest_truncation():
    turns = [("x" * 3000, "y" * 3000)] * 10
    digest = extract_mod.build_digest(turns, max_chars=5000)
    assert len(digest) <= 5100
    assert "[... truncated ...]" in digest


def test_turns_from_messages():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": [{"type": "text", "text": "answer"}]},
        {"role": "tool", "content": "tool output"},
        {"role": "user", "content": "second question"},
    ]
    turns = extract_mod.turns_from_messages(messages)
    assert turns[0] == ("question", "answer")
    assert turns[1][0] == "second question"


def test_search_match_score_ignores_recency_importance(store):
    """A fresh, max-importance fact must not pass the injection gate on
    freshness alone — match_score reflects query-relatedness only."""
    fid = store.add_fact("Interface preferences: dark mode and keyboard shortcuts",
                         kind="user_pref", importance=1.0)
    results = store.search("production server port configuration", top_k=10)
    for r in results:
        if r["id"] == fid:
            assert r["match_score"] < 0.5
            assert r["score"] > r["match_score"]  # rec+imp inflate legacy score


def test_search_results_ordered_by_rrf(store):
    store.add_fact("The status page is served at the address status.example.org", kind="infra")
    store.add_fact("A completely different fact about house cats", kind="note")
    results = store.search("status page address", top_k=5)
    rrfs = [r["rrf"] for r in results]
    assert rrfs == sorted(rrfs, reverse=True)
    assert results[0]["rrf"] > 0


# -- aliases (v2.2) -----------------------------------------------------------------

def test_set_aliases_makes_fact_findable_by_alias_vocabulary(store):
    fid = store.add_fact("Night shift job is active: checks the queue, summary every 4 hours",
                         kind="project")
    store.add_fact("The library card expires in March", kind="note")
    store.add_fact("Photo archive sync runs fine", kind="infra")
    # Alias vocabulary absent from the fact text itself:
    assert store.set_aliases(fid, ["queue watcher", "overnight monitor", "process watchdog"])
    results = store.search("stop watchdog", top_k=3)
    assert results and results[0]["id"] == fid
    assert store.stats()["aliased"] == 1


def test_bm25_weights_text_hit_above_alias_hit(store):
    a = store.add_fact("Greenhouse gateway reboots every night", kind="infra")
    b = store.add_fact("A completely different fact about cats", kind="note")
    store.set_aliases(b, ["greenhouse gateway"])
    store.embedder = DeadEmbedder()  # BM25 lane only: this is about column weights
    results = store.search("greenhouse gateway", top_k=2)
    assert [r["id"] for r in results] == [a, b]  # text match outranks alias-only match


def test_migration_v1_to_v2(tmp_path):
    """A v2.0/2.1 database opens cleanly: aliases column added, FTS rebuilt."""
    import sqlite3 as sq
    db = tmp_path / "old.db"
    conn = sq.connect(db)
    conn.executescript("""
        CREATE TABLE facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,
            kind TEXT NOT NULL DEFAULT 'note', importance REAL NOT NULL DEFAULT 0.5,
            status TEXT NOT NULL DEFAULT 'active', superseded_by INTEGER,
            created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
            invalidated_at INTEGER, last_accessed INTEGER,
            access_count INTEGER NOT NULL DEFAULT 0,
            source TEXT NOT NULL DEFAULT 'manual', session_id TEXT,
            embedding BLOB, emb_model TEXT, meta TEXT NOT NULL DEFAULT '{}');
        CREATE VIRTUAL TABLE facts_fts USING fts5(
            text, content='facts', content_rowid='id',
            tokenize="unicode61 remove_diacritics 2");
        CREATE TABLE maintenance_log (id INTEGER PRIMARY KEY AUTOINCREMENT,
            action TEXT NOT NULL, details TEXT, created_at INTEGER NOT NULL);
        CREATE TABLE schema_version (version INTEGER PRIMARY KEY,
            applied_at INTEGER NOT NULL);
        INSERT INTO schema_version VALUES (1, 0);
        INSERT INTO facts (text, kind, created_at, updated_at)
            VALUES ('Old fact about the port 7000 setting', 'infra', 1, 1);
        INSERT INTO facts_fts(rowid, text)
            VALUES (1, 'Old fact about the port 7000 setting');
    """)
    conn.commit(); conn.close()

    s = store_mod.HamStore(db, embed_model="fake")
    s.embedder = FakeEmbedder()
    assert s.conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 3
    assert s.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='pending_extractions'"
    ).fetchone()
    hits = s.search("port setting", top_k=3)
    assert hits and hits[0]["id"] == 1 and hits[0]["aliases"] == ""
    assert s.set_aliases(1, ["port config"])
    assert s.search("port config", top_k=3)
    s.close()


def test_expand_aliases_with_fake_llm(store):
    f1 = store.add_fact("Night shift job is active", kind="project")
    f2 = store.add_fact("Photo archive sync runs", kind="infra")
    def fake_caller(instructions, payload):
        assert "SEARCH ALIASES" in instructions
        assert f"[{f1}]" in payload and f"[{f2}]" in payload
        return json.dumps({"aliases": {
            str(f1): ["queue watcher", "overnight monitor"],
            str(f2): ["picture backup", "cloud copy"],
            "9999": ["bogus id ignored"],
        }})
    report = extract_mod.expand_aliases(store, llm_caller=fake_caller)
    assert report["expanded"] == 2
    assert store.get(f1)["aliases"] == "queue watcher; overnight monitor"
    assert not store.facts_missing_aliases()


def _port_decision_turns():
    return [("let us settle the port for the new project - make it 7000, "
             "because the other ports in that range are already taken by other services",
             "Understood, port 7000 for the new project; I am writing it to the service "
             "configuration and updating the documentation to match the conventions."),
            ("thanks, remember this as a standing decision for the future",
             "Remembered - port 7000 is recorded as a lasting project decision.")]


def test_extraction_expands_new_facts(store):
    """The session-end flow gives newly added facts aliases in a follow-up call."""
    def fake_caller(instructions, payload):
        if "SEARCH ALIASES" in instructions:
            fid = store.facts_missing_aliases()[0]["id"]
            return json.dumps({"aliases": {str(fid): ["test alias"]}})
        return json.dumps({"operations": [
            {"op": "add", "text": "The new project uses port 7000", "kind": "infra"}],
            "session_summary": None})
    turns = _port_decision_turns()
    report = extract_mod.extract_and_reconcile(store, turns, session_id="s1",
                                               llm_caller=fake_caller,
                                               expand_new=True)
    assert report["added"]
    assert store.get(report["added"][0])["aliases"] == "test alias"


def test_extraction_does_not_expand_by_default(store):
    def fake_caller(instructions, payload):
        assert "SEARCH ALIASES" not in instructions  # no alias follow-up call
        return json.dumps({"operations": [
            {"op": "add", "text": "The new project uses port 7000", "kind": "infra"}],
            "session_summary": None})
    turns = _port_decision_turns()
    report = extract_mod.extract_and_reconcile(store, turns, session_id="s2",
                                               llm_caller=fake_caller)
    assert report["added"]
    assert store.get(report["added"][0])["aliases"] == ""


# -- prefetch query construction ---------------------------------------------------

def test_build_query_long_message_passes_through():
    msg = "x" * 120
    assert ham.build_prefetch_query(msg, "previous", "answer") == msg


def test_build_query_short_message_gets_context():
    q = ham.build_prefetch_query("fix that", "greenhouse gateway setup", "The gateway has a timeout")
    assert "fix that" in q and "greenhouse" in q


def test_build_query_trivial_without_context_is_empty():
    assert ham.build_prefetch_query("ok", "", "") == ""
    assert ham.build_prefetch_query("", "", "") == ""


# -- provider lifecycle ------------------------------------------------------------

@pytest.fixture
def provider(tmp_path):
    p = ham.HamMemoryProvider(config={
        "db_path": str(tmp_path / "prov.db"),
        # Nonexistent model name: the background warm thread fails fast
        # instead of downloading the real model (matters in CI); every test
        # swaps in FakeEmbedder anyway.
        "embed_model": "test/nonexistent-model",
        "extract_enabled": True,
        "extract_provider": "provider-x",
        "extract_model": "model-y",
        "extract_reasoning_effort": "high",
    })
    p.initialize("sess_A", hermes_home=str(tmp_path), platform="cli",
                 agent_context="primary")
    p._store.embedder = FakeEmbedder()
    yield p
    p.shutdown()


def test_provider_prefetch_roundtrip(provider):
    provider._store.add_fact("The status page is served on port 8081 of the build host", kind="infra")
    block = provider.prefetch("where is the status page")
    assert "8081" in block and "HAM recall" in block


def test_provider_prefetch_empty_on_no_match(provider):
    assert provider.prefetch("a completely unrelated query about aliens xyzzy") == ""


def test_provider_prefetch_dedups_recent_injections(provider):
    provider._store.add_fact("The status page is served on port 8081 of the build host", kind="infra")
    first = provider.prefetch("where is the status page")
    assert "8081" in first
    second = provider.prefetch("where is the status page")
    assert "8081" not in second  # already in context from previous turn


def test_provider_short_message_enriched_from_previous_turn(provider):
    provider._store.add_fact(
        "Greenhouse sensor gateway drops readings after a reboot", kind="infra")
    # Filler corpus: single-document FTS5 has idf=0 (BM25 lane scores 0);
    # a few unrelated rows restore realistic term weighting.
    provider._store.add_fact("The library card expires in March", kind="note")
    provider._store.add_fact("Weekly summaries are posted to the team wiki", kind="decision")
    provider._store.add_fact("Photo archive sync runs fine", kind="infra")
    provider.sync_turn(
        "what is going on with the greenhouse sensor gateway?",
        "The greenhouse sensor gateway is up, checking why readings drop after a reboot.",
        session_id="sess_A")
    block = provider.prefetch("and fix it")
    assert "Greenhouse sensor gateway" in block


def test_provider_tool_recall_and_remember(provider):
    res = json.loads(provider.handle_tool_call("ham_memory", {
        "action": "remember", "text": "Test fact stored through the tool", "kind": "note"}))
    assert res["stored"]
    res = json.loads(provider.handle_tool_call("ham_memory", {
        "action": "recall", "query": "fact stored through the tool"}))
    assert res["count"] >= 1
    res = json.loads(provider.handle_tool_call("ham_memory", {
        "action": "forget", "fact_id": res["results"][0]["id"]}))
    assert res["forgotten"]


def test_provider_buffers_and_extracts_on_session_end(provider, monkeypatch):
    calls = {}

    def fake_caller(prov, model, reasoning_effort, allow_fallback):
        calls["route"] = (prov, model, reasoning_effort, allow_fallback)
        def _c(instructions, payload):
            if "SEARCH ALIASES" in instructions:  # follow-up alias call
                return json.dumps({"aliases": {}})
            calls["payload"] = payload
            return json.dumps({"operations": [
                {"op": "add", "text": "New fact from the session", "kind": "note"}],
                "session_summary": None})
        return _c

    monkeypatch.setattr(extract_mod, "default_llm_caller", fake_caller)
    provider.sync_turn(
        "first user message in which we agree that the new project will be "
        "hosted on the build host and will use port 7000",
        "Understood - the project goes on the build host, port 7000; I am adding it to "
        "the service configuration and updating the documentation to match.",
        session_id="sess_A")
    provider.sync_turn(
        "second message that settles something: weekly summaries should go to "
        "the team wiki instead of local files, remember that for the future",
        "Sure, remembered - weekly summaries will be posted to the team wiki.",
        session_id="sess_A")
    provider.on_session_end([])
    assert "first user message" in calls["payload"]
    assert calls["route"] == ("provider-x", "model-y", "high", False)
    assert provider._store.search("new fact from the session", touch=False)


def test_provider_skips_extraction_for_cron_context(tmp_path, monkeypatch):
    p = ham.HamMemoryProvider(config={"db_path": str(tmp_path / "cron.db"),
                                      "embed_model": "test/nonexistent-model"})
    p.initialize("sess_C", hermes_home=str(tmp_path), agent_context="cron")
    p._store.embedder = FakeEmbedder()
    p.sync_turn("cron user msg", "cron reply", session_id="sess_C")
    p.sync_turn("more", "more", session_id="sess_C")
    called = []
    monkeypatch.setattr(extract_mod, "extract_and_reconcile",
                        lambda *a, **k: called.append(1))
    p.on_session_end([])
    assert not called
    p.shutdown()


def test_provider_no_double_extraction(provider, monkeypatch):
    count = []
    monkeypatch.setattr(extract_mod, "extract_and_reconcile",
                        lambda *a, **k: (count.append(1), {"ran": True})[1])
    provider.sync_turn("a", "b", session_id="sess_A")
    provider.sync_turn("c", "d", session_id="sess_A")
    provider.on_session_end([])
    provider.on_session_end([])  # shutdown path fires it again
    assert len(count) == 1


def test_provider_extraction_marker_hashes_content_not_turn_count(provider, monkeypatch):
    calls = []
    monkeypatch.setattr(extract_mod, "default_llm_caller", lambda *a: object())
    monkeypatch.setattr(
        extract_mod, "extract_and_reconcile",
        lambda store, turns, **kwargs: (
            calls.append(list(turns)), {"ran": True, "skipped_reason": ""})[1])

    for marker in ("first content", "second, different content"):
        provider.sync_turn(marker, "answer A", session_id="sess_A")
        provider.sync_turn(marker + " continued", "answer B",
                           session_id="sess_A")
        provider._run_extraction("sess_A")

    assert len(calls) == 2


def test_failed_extraction_is_journaled_and_retried_after_restart(tmp_path, monkeypatch):
    db = tmp_path / "pending.db"
    config = {
        "db_path": str(db),
        "embed_model": "test/nonexistent-model",
        "extract_enabled": True,
        "extract_provider": "provider-x",
        "extract_model": "model-y",
        "extract_reasoning_effort": "high",
    }
    first = ham.HamMemoryProvider(config=config)
    first.initialize("retry-session", hermes_home=str(tmp_path),
                     agent_context="primary")
    first._store.embedder = FakeEmbedder()
    first.sync_turn(
        "we are making a lasting decision about port 7000 for the project and "
        "recording it as the binding configuration of the production environment",
        "I confirm the decision and record port 7000 as a lasting part of the configuration",
        session_id="retry-session")
    first.sync_turn(
        "remember this configuration for the future, because after a restart it "
        "must still apply and must not be replaced by a default value",
        "I will remember it and keep it as a lasting infrastructure fact of the project",
        session_id="retry-session")
    monkeypatch.setattr(
        extract_mod,
        "default_llm_caller",
        lambda *args: (lambda instructions, payload: "not-json"),
    )

    failed = first._run_extraction("retry-session")
    pending = first._store.pending_extractions()
    first.shutdown()

    assert not failed["ran"]
    assert len(pending) == 1
    assert pending[0]["session_id"] == "retry-session"
    assert pending[0]["attempts"] == 1

    second = ham.HamMemoryProvider(config=config)
    second.initialize("fresh-session", hermes_home=str(tmp_path),
                      agent_context="primary")
    second._store.embedder = FakeEmbedder()
    monkeypatch.setattr(
        extract_mod,
        "default_llm_caller",
        lambda *args: (lambda instructions, payload: json.dumps({
            "operations": [{"op": "add", "text": "The project port is 7000",
                            "kind": "infra"}],
            "session_summary": "A lasting project port configuration of 7000 was agreed.",
        })),
    )

    replay = second._replay_pending_extractions()
    remaining = second._store.pending_extractions()
    facts = second._store.search("project port 7000", touch=False)
    second.shutdown()

    assert replay == {"processed": 1, "completed": 1, "failed": 0}
    assert remaining == []
    assert any("7000" in fact["text"] for fact in facts)


def test_replay_failure_does_not_starve_later_journal_entries(store):
    turns = [
        ("first durable conversation input " * 10,
         "first durable response " * 10),
        ("second durable conversation input " * 10,
         "second durable response " * 10),
    ]
    store.enqueue_extraction("marker-a", "session-a", turns)
    store.enqueue_extraction("marker-b", "session-b", turns)

    report = extract_mod.replay_pending_extractions(
        store,
        llm_caller=lambda instructions, payload: "not-json",
        limit=3,
    )

    queued = {row["marker"]: row for row in store.pending_extractions(limit=10)}
    assert report == {"processed": 2, "completed": 0, "failed": 2}
    assert queued["marker-a"]["attempts"] == 1
    assert queued["marker-b"]["attempts"] == 1


def test_replay_zero_limit_does_not_claim_an_entry(store):
    turns = [
        ("durable conversation input " * 10, "durable response " * 10),
        ("second durable input " * 10, "second durable response " * 10),
    ]
    store.enqueue_extraction("marker-zero", "session-zero", turns)

    report = extract_mod.replay_pending_extractions(
        store,
        llm_caller=lambda instructions, payload: "not-json",
        limit=0,
    )

    assert report == {"processed": 0, "completed": 0, "failed": 0}
    assert store.pending_extractions(limit=10)[0]["attempts"] == 0


def test_replay_can_attest_exact_fact_changes(monkeypatch):
    class ReplayStore:
        def pending_extractions(self, limit):
            return [{"marker": "marker-1"}]

        def claim_pending_extraction(self, marker):
            assert marker == "marker-1"
            return {
                "marker": marker,
                "session_id": "session-1",
                "turns": [["user " * 20, "assistant " * 20]] * 2,
            }

        def complete_extraction(self, marker):
            assert marker == "marker-1"

        def fail_extraction(self, marker, error):
            raise AssertionError((marker, error))

    monkeypatch.setattr(
        extract_mod,
        "extract_and_reconcile",
        lambda *args, **kwargs: {
            "ran": True,
            "skipped_reason": "",
            "added": [11],
            "updated": [12],
            "superseded": [{"old": 13, "new": 14}],
            "episode": 15,
        },
    )

    report = extract_mod.replay_pending_extractions(
        ReplayStore(),
        llm_caller=lambda instructions, payload: "unused",
        include_changes=True,
    )

    assert report == {
        "processed": 1,
        "completed": 1,
        "failed": 0,
        "changes": [
            {
                "marker": "marker-1",
                "session_id": "session-1",
                "added": [11],
                "updated": [12],
                "superseded": [{"old": 13, "new": 14}],
                "episode": 15,
            }
        ],
    }


def test_provider_mirrors_builtin_memory_writes(provider):
    metadata = {
        "source_file": "USER.md",
        "nested": {"values": [1, True, None]},
        "api_token": "must-not-be-stored",
        "authorization": "Bearer DEMO-CREDENTIAL",
        "old_text": "Previous text with Bearer DEMO-CREDENTIAL",
        "x-api-key": "DEMO-HEADER-CREDENTIAL",
        "api-key": "DEMO-ALT-CREDENTIAL",
        "basic_auth": "Authorization: Basic REVNTzpQQVNT",
        "url": "https://example.invalid/?api_key=DEMO-QUERY-CREDENTIAL&ok=1",
        "target": "untrusted-target",
        "action": "untrusted-action",
    }
    provider.on_memory_write(
        "add", "user", "Alex works in the Pacific/Auckland time zone", metadata)
    facts = provider._store.search("Alex time zone", touch=False)
    assert facts and facts[0]["kind"] == "user_pref"
    assert facts[0]["source"] == "builtin"
    assert facts[0]["meta"]["source_file"] == "USER.md"
    assert facts[0]["meta"]["nested"] == {"values": [1, True, None]}
    assert facts[0]["meta"]["api_token"] == "[REDACTED]"
    assert facts[0]["meta"]["authorization"] == "[REDACTED]"
    assert facts[0]["meta"]["old_text"] == "Previous text with Bearer [REDACTED]"
    assert facts[0]["meta"]["x-api-key"] == "[REDACTED]"
    assert facts[0]["meta"]["api-key"] == "[REDACTED]"
    assert facts[0]["meta"]["basic_auth"] == "Authorization: Basic [REDACTED]"
    assert "api_key=[REDACTED]" in facts[0]["meta"]["url"]
    assert "DEMO-HEADER-CREDENTIAL" not in json.dumps(facts[0]["meta"])
    assert "DEMO-QUERY-CREDENTIAL" not in json.dumps(facts[0]["meta"])
    assert facts[0]["meta"]["target"] == "user"
    assert facts[0]["meta"]["action"] == "add"


def test_provider_session_switch_carries_buffer(provider):
    provider.sync_turn("msg", "reply", session_id="sess_A")
    provider.on_session_switch("sess_B", parent_session_id="sess_A", reset=False)
    assert provider._turn_buffer.get("sess_B")
    assert provider._session_id == "sess_B"


def test_reset_journals_extraction_before_starting_daemon(provider, monkeypatch):
    long_user = "durable preference " * 12
    long_assistant = "acknowledged preference " * 12
    provider.sync_turn(long_user, long_assistant, session_id="sess_A")
    provider.sync_turn(long_user, long_assistant, session_id="sess_A")

    started = []

    class DeferredThread:
        def __init__(self, *, target, args=(), daemon=None, name=None):
            self.target = target
            self.args = args

        def start(self):
            started.append((self.target, self.args))

    monkeypatch.setattr(ham.threading, "Thread", DeferredThread)
    provider.on_session_switch("sess_B", parent_session_id="sess_A", reset=True)

    queued = provider._store.pending_extractions()
    assert len(queued) == 1
    assert queued[0]["session_id"] == "sess_A"
    assert queued[0]["status"] == "processing"
    assert provider._turn_buffer.get("sess_A") is None
    assert len(started) == 1


# -- CLI health -----------------------------------------------------------------

class FakeCliStore:
    def __init__(self, *, available=True, coverage=100.0, reembed_status=None,
                 pending=0):
        self.available = available
        self.coverage = coverage
        self.reembed_status = reembed_status
        self.pending = pending

    def stats(self, probe_embedder=False):
        assert probe_embedder
        return {
            "schema_version": 3,
            "active": 2,
            "active_embedded": int(self.coverage == 100.0) * 2,
            "active_missing_embeddings": int(self.coverage < 100.0) * 2,
            "embedding_coverage_pct": self.coverage,
            "pending_extractions": self.pending,
            "embedder": {
                "available": self.available,
                "state": "ready" if self.available else "unavailable",
                "dependencies": {},
            },
        }

    def reembed_missing(self, *, report=False):
        assert report
        nothing = self.reembed_status == "nothing_to_do"
        return {"status": self.reembed_status, "embedded": 0,
                "missing_before": 0 if nothing else 2,
                "remaining": 0 if nothing else 2}

    def close(self):
        pass


def test_cli_health_and_strict_status_return_nonzero_on_embedding_failure(monkeypatch):
    monkeypatch.setattr(cli_mod, "_open_store",
                        lambda: FakeCliStore(available=False, coverage=100.0))
    health_rc = cli_mod.ham_command(SimpleNamespace(
        ham_command="health", min_coverage=90.0, strict=False))
    strict_status_rc = cli_mod.ham_command(SimpleNamespace(
        ham_command="status", min_coverage=90.0, strict=True))
    normal_status_rc = cli_mod.ham_command(SimpleNamespace(
        ham_command="status", min_coverage=90.0, strict=False))

    assert health_rc != 0
    assert strict_status_rc != 0
    assert normal_status_rc in (None, 0)


def test_cli_health_returns_nonzero_below_coverage_threshold(monkeypatch):
    monkeypatch.setattr(cli_mod, "_open_store",
                        lambda: FakeCliStore(available=True, coverage=49.0))
    rc = cli_mod.ham_command(SimpleNamespace(
        ham_command="health", min_coverage=50.0, strict=False))
    assert rc != 0


def test_cli_health_returns_nonzero_with_pending_extractions(monkeypatch):
    monkeypatch.setattr(cli_mod, "_open_store",
                        lambda: FakeCliStore(pending=1))
    rc = cli_mod.ham_command(SimpleNamespace(
        ham_command="health", min_coverage=95.0, strict=False))
    assert rc != 0


def test_cli_health_reports_schema_version(monkeypatch, capsys):
    monkeypatch.setattr(cli_mod, "_open_store", lambda: FakeCliStore())

    rc = cli_mod.ham_command(SimpleNamespace(
        ham_command="health", min_coverage=100.0, strict=False))
    payload = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert payload["schema_version"] == 3


@pytest.mark.parametrize("status, expected", [
    ("nothing_to_do", 0),
    ("embedder_unavailable", 2),
])
def test_cli_reembed_strict_distinguishes_noop_from_failure(
        monkeypatch, status, expected):
    monkeypatch.setattr(cli_mod, "_open_store",
                        lambda: FakeCliStore(reembed_status=status))
    rc = cli_mod.ham_command(SimpleNamespace(
        ham_command="reembed", strict=True))
    assert rc == expected


def test_cli_parser_exposes_health_and_strict_modes():
    import argparse
    parser = argparse.ArgumentParser()
    cli_mod.register_cli(parser)

    assert parser.parse_args(["health", "--min-coverage", "75"]).min_coverage == 75
    assert parser.parse_args(["status", "--strict"]).strict is True
    assert parser.parse_args(["reembed", "--strict"]).strict is True
    assert parser.parse_args(["replay-pending", "--limit", "3"]).limit == 3
