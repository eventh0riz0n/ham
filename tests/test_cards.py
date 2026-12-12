"""Tests for nightly topic cards (cards_enabled) and the housekeeping proposals.

No network: the review caller is a fake. Run like test_ham_v2.py.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time

import pytest

from test_planner import FOLLOW_UP, MESSAGES, PREV_ASST, PREV_USER, Recorder, _provider, _turns, ham

cards = ham._cards


def _vec(*hot, dim=16):
    import numpy as np
    v = np.zeros(dim, dtype="float32")
    for h in hot:
        v[h] = 1.0
    return v


def _facts(groups):
    out, fid = [], 1
    for g, (hot, word) in enumerate(groups):
        for i in range(6):
            out.append({"id": fid, "text": f"{word} topic {word} detail{i} {word}", "kind": "project",
                        "importance": 0.5, "created_at": 1000 + fid, "updated_at": 1000 + fid,
                        "emb": _vec(*hot)})
            fid += 1
    return out


# -- pure helpers ---------------------------------------------------------------------

def test_cluster_separates_topics_and_respects_cap():
    facts = _facts([((0, 1), "alpha"), ((5, 6), "bravo"), ((10, 11), "backup")])
    vocab = cards.fit_vocab([f["text"] for f in facts], max_df=0.5)
    X = cards.features(facts, vocab)
    groups = cards.cluster(X, threshold=0.3, cap=50)
    assert sorted(len(g) for g in groups) == [6, 6, 6]
    assert all(len({facts[i]["text"].split()[0] for i in g}) == 1 for g in groups)
    capped = cards.cluster(X, threshold=0.3, cap=4)
    assert max(len(g) for g in capped) <= 4


def test_extra_stopwords_are_excluded_from_the_vocabulary():
    texts = ["Alex prefers port 8080 for Foo", "Alex moved Foo to port 8443", "Alex likes tables"]
    assert "alex" in cards.fit_vocab(texts, max_df=1.0)["terms"]
    stop = cards.stopwords(["Alex"])
    assert "alex" not in cards.fit_vocab(texts, max_df=1.0, stop=stop)["terms"]
    assert cards.stopwords(None) is ham._prompts.STOPWORDS
    assert {"the", "with", "alex"} <= stop               # built-in function words kept
    assert "eclair" in cards.stopwords(["\u00c9clair"])   # config words are folded


def test_parse_card_drops_uncited_lines_and_invalid_housekeeping():
    members, kinds = {1, 2, 3}, {1: "decision", 2: "project", 3: "note"}
    raw = json.dumps({
        "title": "Topic", "keywords": ["a", "b"],
        "state": ["works [#1]", "no source", "foreign [#99]"],
        "decisions": ["decision [#2, #3]"], "changes": ["old [#7]"], "open": [], "contradictions": [],
        "housekeeping": [
            {"type": "duplicate", "replace": [2], "keep": [3], "confidence": "high"},
            {"type": "duplicate", "replace": [2], "keep": [], "confidence": "high"},      # no keeper
            {"type": "noise", "replace": [3], "keep": [], "confidence": "high"},
            {"type": "contradiction", "replace": [1], "keep": [2], "confidence": "high"},  # decision
            {"type": "outdated", "replace": [99], "keep": [2], "confidence": "high"},     # not a member
            {"type": "delete", "replace": [3], "keep": [], "confidence": "high"},        # unknown action
            {"type": "noise", "replace": [3], "keep": [3], "confidence": "high"},        # overlap
        ]})
    body, hk, stats = cards.parse_card(raw, members, {7}, kinds)
    assert body["state"] == ["works [#1]"]
    assert body["changes"] == ["old [#7]"]          # history ids may be cited in 'changes'
    assert stats["dropped_uncited"] == 2
    assert [(h["type"], h["route"]) for h in hk] == [
        ("duplicate", "auto"), ("noise", "auto"), ("contradiction", "owner")]
    assert stats["hk_invalid"] == 4
    assert cards.parse_card("not json", members, set(), kinds)[0] is None


@pytest.mark.parametrize("typ,conf,touches,route", [
    ("duplicate", "high", True, "auto"),
    ("duplicate", "medium", False, "skip"),
    ("noise", "high", False, "auto"),
    ("noise", "high", True, "skip"),
    ("contradiction", "high", True, "owner"),
    ("outdated", "high", True, "owner"),
    ("outdated", "high", False, "auto"),
    ("contradiction", "low", True, "skip"),
])
def test_housekeeping_route_policy(typ, conf, touches, route):
    assert cards.housekeeping_route(typ, conf, touches) == route
    assert route in cards.ROUTES


def test_render_card_budget_drops_low_priority_first():
    body = {"title": "T", "state": ["s" * 200 + " [#1]"], "decisions": ["d" * 200 + " [#1]"],
            "contradictions": [], "open": ["o" * 200 + " [#1]"], "changes": ["z" * 200 + " [#1]"] * 3}
    card = {"title": "T", "facts_as_of": int(time.time()), "body": body}
    full = cards.render_card(card, 100000)
    short = cards.render_card(card, 700)
    assert len(short) <= 700 < len(full)
    assert "s" * 200 in short and "d" * 200 in short and "z" * 200 not in short
    assert short.startswith("## HAM topic card: T")


def test_select_card_needs_min_hits_and_honours_exclude():
    member_of = {1: 10, 2: 10, 3: 20, 4: 20, 5: 30}
    assert cards.select_card_id([[5, 1]], member_of, 2) is None
    assert cards.select_card_id([[5, 1], [2]], member_of, 2) == 10
    assert cards.select_card_id([[3, 1], [4, 2]], member_of, 2) == 20   # higher-ranked votes win
    assert cards.select_card_id([[3, 1], [4, 2]], member_of, 2, exclude={20}) == 10
    assert cards.select_card_id([[5]], member_of, 1) == 30


# -- nightly job on a real (tiny) HAM store -------------------------------------------

def _ham_db(tmp_path):
    p = _provider(tmp_path, enabled=False)
    store = p._store
    for word in ("alpha", "bravo", "backup"):
        for i in range(6):
            store.add_fact(f"{word} {word} agreement number {i} {word}", kind="project")
    path = store.db_path
    return p, store, path


class FakeReviewer:
    def __init__(self):
        self.calls = []
        self.instructions = []

    def __call__(self, instructions, payload):
        self.instructions.append(instructions)
        self.calls.append(payload)
        ids = [int(x) for x in re.findall(r"^\[#(\d+)\]", payload, re.M)]
        body = {"title": "Topic", "keywords": ["x"], "state": [f"state [#{ids[0]}]"], "decisions": [],
                "changes": [], "open": [], "contradictions": [],
                "housekeeping": [{"type": "duplicate", "replace": [ids[1]], "keep": [ids[2]],
                                  "confidence": "high", "reason": "test"}]}
        return json.dumps(body), {"s": 0.0}


def test_nightly_is_incremental_and_never_writes_the_ham_db(tmp_path):
    p, store, path = _ham_db(tmp_path)
    # The fake embedder writes vectors under model "fake"; the job reads the same model name.
    con = sqlite3.connect(str(path))
    con.execute("UPDATE facts SET emb_model='fake'")
    con.commit()
    con.close()
    before = path.read_bytes()
    reviewer = FakeReviewer()
    cards_db = tmp_path / "ham_cards.db"
    st = cards.run_nightly(path, cards_db, caller=reviewer, emb_model="fake", workers=1, log=lambda *_: None)
    assert st["mode"] == "full" and st["cards"] >= 3 and st["calls"] == st["cards"] == len(reviewer.calls)
    assert path.read_bytes() == before                      # HAM DB untouched (opened read-only)
    assert set(reviewer.instructions) == {ham._prompts.render("review")}  # default prompt
    again = cards.run_nightly(path, cards_db, caller=reviewer, emb_model="fake", workers=1, log=lambda *_: None)
    assert again["dirty"] == 0 and again["calls"] == 0      # nothing changed -> no review call
    # one fact superseded -> only its card is rebuilt, with the configured prompt
    victim = store.list_facts(limit=1)[0]["id"]
    store.invalidate(victim, reason="test")
    third = cards.run_nightly(path, cards_db, caller=reviewer, emb_model="fake", workers=1,
                              instructions="custom review prompt", log=lambda *_: None)
    assert third["dirty"] == 1 and third["calls"] == 1 and third["removed_members"] == 1
    assert reviewer.instructions[-1] == "custom review prompt"
    items = cards.housekeeping_items(cards_db)
    assert items and {it["route"] for it in items} <= set(cards.ROUTES)
    p.shutdown()


def test_apply_housekeeping_supersedes_and_keeps_history(tmp_path):
    p, store, _ = _ham_db(tmp_path)
    a = store.add_fact("Orchid has listened on port 8080 since June", kind="infra")
    b = store.add_fact("Orchid port 8080", kind="infra")
    noise = store.add_fact("Commit abc123 deployed today", kind="note")
    items = [{"type": "duplicate", "replace": [b], "keep": [a], "route": "auto", "reason": "dup"},
             {"type": "noise", "replace": [noise], "keep": [], "route": "auto", "reason": "log"},
             {"type": "contradiction", "replace": [a], "keep": [b], "route": "owner", "reason": "x"}]
    done = cards.apply_housekeeping(store, items)
    assert done == {"superseded": 1, "invalidated": 1, "skipped": 0}
    assert store.get(b)["status"] == "superseded" and store.get(b)["superseded_by"] == a
    assert store.get(noise)["status"] == "superseded"
    assert store.get(a)["status"] == "active"               # 'owner' route never applied
    assert store.get(b)["text"] == "Orchid port 8080"       # history kept verbatim
    p.shutdown()


# -- provider integration -------------------------------------------------------------

def _cards_sidecar(tmp_path, store, fact_ids, title="Orchid monitoring"):
    cs = cards.CardStore(tmp_path / "ham_cards.db")
    cid = cs.new_card(fact_ids, "sig")
    cs.save_body(cid, {"title": title, "keywords": [], "state": [f"Orchid is up [#{fact_ids[0]}]"],
                       "decisions": [], "changes": [], "open": [], "contradictions": []}, [], "sig",
                 int(time.time()), "test")
    cs.close()
    return tmp_path / "ham_cards.db"


def test_cards_off_output_is_identical_to_before(tmp_path):
    expected = _turns(_provider(tmp_path / "a", enabled=False), MESSAGES)
    p = _provider(tmp_path / "b", enabled=False)
    ids = [f["id"] for f in p._store.list_facts(limit=50)]
    side = _cards_sidecar(tmp_path / "b", p._store, ids)
    q = _provider(tmp_path / "b", enabled=False, cards_path=str(side))   # cards_enabled absent = off
    assert _turns(q, MESSAGES) == expected
    assert q._cards_index is None
    p.shutdown()
    q.shutdown()


def test_card_injected_first_once_and_without_model_call(tmp_path):
    p = _provider(tmp_path, enabled=False)
    ids = [f["id"] for f in p._store.list_facts(limit=50)]
    side = _cards_sidecar(tmp_path, p._store, ids)
    p.shutdown()
    q = _provider(tmp_path, enabled=False, cards_enabled=True, cards_path=str(side), cards_min_hits=1)
    q.sync_turn(PREV_USER, PREV_ASST, session_id="sess_A")
    block = q.prefetch("and fix it", session_id="sess_A")
    assert block.startswith("## HAM topic card: Orchid monitoring")
    assert block.index("## HAM topic card") < block.index("## HAM recall")
    block2 = q.prefetch("and what about the greenhouse gateway and the photo archive?", session_id="sess_A")
    assert "## HAM topic card" not in block2                 # same card not repeated within 3 turns
    q.shutdown()


def test_card_with_planner_uses_per_query_lists(tmp_path):
    p = _provider(tmp_path, enabled=False)
    by_text = {f["text"]: f["id"] for f in p._store.list_facts(limit=50)}
    orchid = by_text["Orchid listens on port 8080"]
    archive = by_text["Photo archive sync runs fine"]
    side = _cards_sidecar(tmp_path, p._store, [orchid, archive], title="Infra")
    p.shutdown()
    rec = Recorder('{"queries": ["Orchid port 8080", "Photo archive"]}')
    q = _provider(tmp_path, enabled=True, caller=rec, cards_enabled=True, cards_path=str(side))
    q.sync_turn(PREV_USER, PREV_ASST, session_id="sess_A")
    block = q.prefetch(FOLLOW_UP, session_id="sess_A")
    assert block.startswith("## HAM topic card: Infra")
    assert q._last_recall_info["card"] is not None and q._last_recall_info["lists"]
    q.shutdown()


def test_missing_or_corrupt_sidecar_means_facts_only(tmp_path):
    expected = _turns(_provider(tmp_path / "a", enabled=False), MESSAGES)
    q = _provider(tmp_path / "b", enabled=False, cards_enabled=True, cards_path=str(tmp_path / "none.db"))
    assert _turns(q, MESSAGES) == expected
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a database")
    r = _provider(tmp_path / "c", enabled=False, cards_enabled=True, cards_path=str(bad))
    assert _turns(r, MESSAGES) == expected
    q.shutdown()
    r.shutdown()
