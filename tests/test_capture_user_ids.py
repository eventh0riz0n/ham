"""capture_user_ids: automatic capture only for the listed people.

Ids below are invented. Recall and explicit writes keep working for everyone.
"""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock

import pytest

from test_ham_v2 import FakeEmbedder, ham

MESSAGES = [{"role": "user", "content": "my bike is the blue one"},
            {"role": "assistant", "content": "Noted, the blue bike."}]


def _mock_provider(monkeypatch, tmp_path, config, **init):
    store = MagicMock()
    store.claim_pending_extraction.return_value = None
    monkeypatch.setattr(ham, "HamStore", MagicMock(return_value=store))
    monkeypatch.setattr(ham.threading, "Thread", MagicMock())
    provider = ham.HamMemoryProvider(config=config)
    provider.initialize("session-1", hermes_home=str(tmp_path), **init)
    return provider, store


def _captures(provider, store) -> bool:
    """Whether a turn is buffered and journaled for extraction (every trigger)."""
    provider.sync_turn("my bike is the blue one", "Noted, the blue bike.")
    buffered = bool(provider._turn_buffer)
    provider.on_pre_compress(MESSAGES)
    provider.on_session_end(MESSAGES)
    provider.on_session_switch("session-2", reset=True)
    assert store.enqueue_extraction.called == buffered
    return buffered


@pytest.mark.parametrize("value,expected", [
    (None, None),
    ([], None),
    ("", None),
    ("  ", None),
    (["111", 222], frozenset({"111", "222"})),
    ("111", frozenset({"111"})),            # one id as a string, not "1"
    (111, frozenset({"111"})),              # one id as an integer
    ("111, 222 333", frozenset({"111", "222", "333"})),
    ([" 111 ", ""], frozenset({"111"})),
    ({"111": True}, frozenset()),           # unusable: on, nobody listed
    (True, frozenset()),
    ([None], frozenset()),
    ([1.5, "111"], frozenset({"111"})),
])
def test_capture_user_ids_parsing(value, expected):
    assert ham.capture_user_ids(value) == expected


def test_listed_person_is_captured(monkeypatch, tmp_path):
    provider, store = _mock_provider(
        monkeypatch, tmp_path, {"capture_user_ids": ["111", "222"]},
        platform="telegram", agent_context="primary", user_id="222")
    assert provider._agent_context == "primary"
    assert _captures(provider, store)


def test_unlisted_person_is_not_captured(monkeypatch, tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        provider, store = _mock_provider(
            monkeypatch, tmp_path, {"capture_user_ids": ["111"]},
            platform="telegram", agent_context="primary", user_id="999")
    assert provider._agent_context == ham.NOT_LISTED_CONTEXT
    assert not _captures(provider, store)
    assert "999" not in caplog.text  # the log line names no user


def test_session_without_user_id_is_not_captured(monkeypatch, tmp_path):
    provider, store = _mock_provider(
        monkeypatch, tmp_path, {"capture_user_ids": ["111"]}, platform="cli")
    assert provider._agent_context == ham.NOT_LISTED_CONTEXT
    assert not _captures(provider, store)


@pytest.mark.parametrize("config", [{}, {"capture_user_ids": []}, {"capture_user_ids": ""},
                                    {"capture_user_ids": None}])
def test_empty_list_keeps_todays_behaviour(monkeypatch, tmp_path, config):
    provider, store = _mock_provider(monkeypatch, tmp_path, config, platform="cli")
    assert provider._agent_context == "primary"
    assert _captures(provider, store)
    # With nothing buffered, the host transcript is still extracted.
    provider, store = _mock_provider(monkeypatch, tmp_path, config, platform="cli")
    provider.on_session_end(MESSAGES)
    assert store.enqueue_extraction.called


def test_scalar_id_is_one_id_not_its_characters(monkeypatch, tmp_path):
    provider, store = _mock_provider(
        monkeypatch, tmp_path, {"capture_user_ids": "111"},
        platform="telegram", user_id="1")
    assert provider._agent_context == ham.NOT_LISTED_CONTEXT
    provider, store = _mock_provider(
        monkeypatch, tmp_path, {"capture_user_ids": 111},  # integer, as YAML reads it
        platform="telegram", user_id="111")
    assert provider._agent_context == "primary"
    assert _captures(provider, store)


def test_alternate_user_id_matches(monkeypatch, tmp_path):
    provider, _ = _mock_provider(
        monkeypatch, tmp_path, {"capture_user_ids": ["alias-111"]},
        platform="whatsapp", user_id="primary-999", user_id_alt="alias-111")
    assert provider._agent_context == "primary"


def test_non_conversation_contexts_are_unchanged(monkeypatch, tmp_path):
    provider, store = _mock_provider(
        monkeypatch, tmp_path, {"capture_user_ids": ["111"]},
        platform="cron", agent_context="cron", user_id="111")
    assert provider._agent_context == "cron"
    assert not _captures(provider, store)


def test_unusable_value_captures_nobody(monkeypatch, tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        provider, store = _mock_provider(
            monkeypatch, tmp_path, {"capture_user_ids": {"111": True}},
            platform="telegram", user_id="111")
    assert provider._agent_context == ham.NOT_LISTED_CONTEXT
    assert not _captures(provider, store)
    assert "capture_user_ids" in caplog.text


def test_listed_session_never_extracts_the_shared_transcript(monkeypatch, tmp_path):
    # A listed person's agent with nothing buffered (e.g. after a restart):
    # the host transcript of a shared thread may hold other people's turns.
    provider, store = _mock_provider(
        monkeypatch, tmp_path, {"capture_user_ids": ["111"]},
        platform="telegram", user_id="111")
    provider.on_session_end(MESSAGES)
    provider.on_pre_compress(MESSAGES)
    assert not store.enqueue_extraction.called


# -- recall and explicit writes for an unlisted person --------------------------

@pytest.fixture
def unlisted(tmp_path):
    p = ham.HamMemoryProvider(config={
        "db_path": str(tmp_path / "shared.db"),
        "embed_model": "test/nonexistent-model",
        "prefetch_min_match": 0.25,
        "capture_user_ids": ["111"],
    })
    p.initialize("guest-session", hermes_home=str(tmp_path), platform="telegram",
                 agent_context="primary", user_id="999")
    p._store.embedder = FakeEmbedder()
    assert p._agent_context == ham.NOT_LISTED_CONTEXT
    yield p
    p.shutdown()


def test_explicit_remember_and_recall_work_for_an_unlisted_person(unlisted):
    res = json.loads(unlisted.handle_tool_call("ham_memory", {
        "action": "remember", "text": "The guest room key is in the blue box", "kind": "note"}))
    assert res["stored"]
    res = json.loads(unlisted.handle_tool_call("ham_memory", {
        "action": "recall", "query": "where is the guest room key"}))
    assert res["count"] >= 1
    unlisted.on_memory_write("add", "memory", "The guest prefers tea over coffee")
    assert unlisted._store.search("guest prefers tea", touch=False)


def test_unlisted_person_keeps_recall_context_but_nothing_is_journaled(unlisted):
    store = unlisted._store
    store.add_fact("Greenhouse sensor gateway drops readings after a reboot", kind="infra")
    for text, kind in [("The library card expires in March", "note"),
                       ("Weekly summaries are posted to the team wiki", "decision"),
                       ("Photo archive sync runs fine", "infra")]:
        store.add_fact(text, kind=kind)
    unlisted.sync_turn(
        "what is going on with the greenhouse sensor gateway?",
        "The greenhouse sensor gateway is up, checking why readings drop after a reboot.",
        session_id="guest-session")
    assert unlisted._turn_buffer == {}
    assert "Greenhouse sensor gateway" in unlisted.prefetch("and fix it")
    unlisted.on_session_end(MESSAGES)
    assert store.stats()["pending_extractions"] == 0
    assert store.conn.execute("SELECT COUNT(*) FROM pending_extractions").fetchone()[0] == 0
    unlisted.on_session_switch("guest-session-2", reset=True)
    assert unlisted._context_turn == {}


def test_planner_runs_for_an_unlisted_person(tmp_path):
    p = ham.HamMemoryProvider(config={
        "db_path": str(tmp_path / "planner.db"), "embed_model": "test/nonexistent-model",
        "planner_enabled": True, "capture_user_ids": ["111"]})
    p.initialize("guest-session", hermes_home=str(tmp_path), platform="telegram", user_id="999")
    try:
        assert p._agent_context == ham.NOT_LISTED_CONTEXT
        assert p._planner_active()
    finally:
        p.shutdown()


@pytest.mark.parametrize("user_id,promised", [("111", True), ("999", False)])
def test_prompt_promises_extraction_only_where_it_happens(monkeypatch, tmp_path, user_id, promised):
    provider, store = _mock_provider(
        monkeypatch, tmp_path, {"capture_user_ids": ["111"]},
        platform="telegram", agent_context="primary", user_id=user_id)
    store.stats.return_value = {"active": 3}
    block = provider.system_prompt_block()
    assert "ham_memory tool" in block
    assert ("extracted automatically" in block) is promised
