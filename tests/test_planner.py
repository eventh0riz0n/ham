"""Tests for the opt-in recall query planner (planner_enabled).

No network: every test injects a fake planner caller. Run like test_ham_v2.py.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import logging
import sys
import threading
import time
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _load_plugin():
    name = "_hermes_user_memory.ham"
    if name in sys.modules:
        return sys.modules[name]
    parent_spec = importlib.machinery.ModuleSpec("_hermes_user_memory", None, is_package=True)
    parent_spec.submodule_search_locations = []
    sys.modules.setdefault("_hermes_user_memory", importlib.util.module_from_spec(parent_spec))
    spec = importlib.util.spec_from_file_location(
        name, str(PLUGIN_DIR / "__init__.py"), submodule_search_locations=[str(PLUGIN_DIR)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ham = _load_plugin()


class FakeEmbedder:
    """Bag-of-words md5-bucket projection (same as test_ham_v2.FakeEmbedder)."""

    model_name = "fake"

    def warm(self):
        return True

    def embed(self, texts):
        import numpy as np
        out = []
        for t in texts:
            vec = np.zeros(64, dtype="float32")
            for w in t.lower().split():
                vec[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            n = np.linalg.norm(vec)
            out.append(list((vec / n) if n else vec))
        return out


# Fictional fixtures.
GATEWAY = "Greenhouse sensor gateway"
FACTS = [
    ("Greenhouse sensor gateway drops readings after a reboot", "infra"),
    ("The library card expires in March", "note"),
    ("Weekly summaries are posted to the team wiki", "decision"),
    ("Photo archive sync runs fine", "infra"),
    ("Project Foo: the reviewer sets the review rules", "decision"),
    ("Orchid listens on port 8080", "infra"),
]
PREV_USER = "what is going on with the greenhouse sensor gateway?"
PREV_ASST = "The greenhouse sensor gateway is up, checking why readings drop after a reboot."
FOLLOW_UP = "what about that one?"


def _provider(tmp_path, *, enabled, caller=None, context="primary", **extra):
    cfg = {
        "db_path": str(tmp_path / "planner.db"),
        "embed_model": "test/nonexistent-model",
        "extract_enabled": False,
        "extract_provider": "provider-x",
        "extract_model": "model-y",
        "prefetch_min_match": 0.25,
        "planner_enabled": enabled,
        **extra,
    }
    p = ham.HamMemoryProvider(config=cfg)
    p.initialize("sess_A", hermes_home=str(tmp_path), platform="cli", agent_context=context)
    p._store.embedder = FakeEmbedder()
    if not p._store.stats()["active"]:
        for text, kind in FACTS:
            p._store.add_fact(text, kind=kind)
    if caller is not None:
        p._planner_caller = caller
    return p


class Recorder:
    def __init__(self, reply="", *, sleep=0.0, exc=None):
        self.reply, self.sleep, self.exc = reply, sleep, exc
        self.calls = []
        self.instructions = []

    def __call__(self, instructions, payload):
        self.instructions.append(instructions)
        self.calls.append(payload)
        if self.sleep:
            time.sleep(self.sleep)
        if self.exc:
            raise self.exc
        return self.reply


def _turns(p, messages):
    """Same conversation for any provider: previous turn, then the messages."""
    p.sync_turn(PREV_USER, PREV_ASST, session_id="sess_A")
    return [p.prefetch(m, session_id="sess_A") for m in messages]


# -- pure helpers -------------------------------------------------------------------

@pytest.mark.parametrize("msg", [
    "ok", "OK!", "Ok 👌", "Súper", "super", "thanks", "Thank you!", "super, thanks",
    "👍", "...", "cheers", "great", "Perfect",
])
def test_ack_messages_are_detected(msg):
    assert ham.is_ack_message(msg)


@pytest.mark.parametrize("msg", [
    "Yes", "Yes / yes", "no", "yes, add it", "and fix it", "1 and 2 - yes please",
    "Ok and how are today's changes going?", "delete", "Which tool?", "ok, fix it",
])
def test_non_ack_messages_go_to_planner(msg):
    assert not ham.is_ack_message(msg)


def test_ack_words_config_extends_the_default_list():
    words = ham.ack_words(["Hola", "Gracias!", "Très bien"])
    assert ham.is_ack_message("hola, gracias", words)
    assert ham.is_ack_message("TRES BIEN", words)   # config words and messages are folded
    assert not ham.is_ack_message("hola, gracias")
    assert ham.is_ack_message("ok", words)          # defaults kept
    assert ham.ack_words(None) == ham._prompts.ACK_WORDS
    assert ham.ack_words(42) == ham._prompts.ACK_WORDS  # not a list: ignored


def test_parse_planner_queries_variants():
    parse = ham.parse_planner_queries
    assert parse('{"queries": ["a b", "c"]}') == ["a b", "c"]
    assert parse('```json\n{"queries": ["x"]}\n```') == ["x"]
    assert parse('Here: {"queries": ["x"]}') == ["x"]
    assert parse('{"queries": []}') == []
    assert parse('{"queries": ["  dup  ", "Dup", 7, null, "", "b", "c", "d"]}') == ["dup", "b", "c"]
    assert parse('{"queries": "not a list"}') is None
    assert parse('{"other": []}') is None
    assert parse("not json at all") is None
    assert parse("") is None
    long_q = "x" * 1000
    assert parse(json.dumps({"queries": [long_q]})) == ["x" * ham.PLANNER_QUERY_CHARS]


def test_round_robin_merge_order_dedup_and_cap():
    a = [{"id": 1}, {"id": 2}, {"id": 3}]
    b = [{"id": 4}, {"id": 1}, {"id": 5}]
    c = [{"id": 6}]
    ids = lambda rs: [r["id"] for r in rs]  # noqa: E731
    assert ids(ham.merge_round_robin([a, b, c], 4)) == [1, 4, 6, 2]
    assert ids(ham.merge_round_robin([a, b, c], 10)) == [1, 4, 6, 2, 3, 5]
    assert ids(ham.merge_round_robin([[], b], 2)) == [4, 1]
    assert ham.merge_round_robin([], 4) == []
    # Stable: query order decides ties, same input gives same output.
    assert ids(ham.merge_round_robin([b, a], 4)) == [4, 1, 2, 5]


def test_planner_payload_carries_previous_turn():
    payload = ham.build_planner_payload("and fix it", "u" * 2000, "a" * 3000)
    assert payload.count("u") >= ham.PLANNER_PREV_USER_CHARS
    assert "u" * (ham.PLANNER_PREV_USER_CHARS + 1) not in payload
    assert "a" * (ham.PLANNER_PREV_ASST_CHARS + 1) not in payload
    assert payload.endswith("and fix it")


@pytest.mark.parametrize("value,expected", [
    (None, 6.0), ("abc", 6.0), (float("nan"), 6.0), (30, 7.0), (10.0, 7.0),
    (0, 0.5), (-3, 0.5), ("4.5", 4.5), (6, 6.0),
])
def test_planner_timeout_is_clamped_under_host_cap(value, expected):
    assert ham._planner_timeout(value) == expected


def test_planner_defaults_off_and_inherits_extract_route(tmp_path):
    p = ham.HamMemoryProvider(config={})
    assert p._planner_enabled is False
    assert p._planner_timeout == ham.PLANNER_DEFAULT_TIMEOUT
    assert (p._planner_provider, p._planner_model) == ("", "")
    q = ham.HamMemoryProvider(config={"extract_provider": "prov", "extract_model": "mod"})
    assert (q._planner_provider, q._planner_model) == ("prov", "mod")
    r = ham.HamMemoryProvider(config={"extract_provider": "prov", "planner_provider": "pp",
                                      "planner_model": "pm"})
    assert (r._planner_provider, r._planner_model) == ("pp", "pm")


# -- provider behaviour ---------------------------------------------------------------

MESSAGES = ["and fix it", "where does orchid run and which port", "ok", "and fix it"]


def _baseline(tmp_path, name):
    off = _provider(tmp_path / name, enabled=False)
    try:
        return _turns(off, MESSAGES)
    finally:
        off.shutdown()


def test_disabled_never_calls_planner_and_keeps_queue_prefetch(tmp_path, caplog):
    rec = Recorder('{"queries": ["Orchid port"]}')
    p = _provider(tmp_path, enabled=False, caller=rec)
    with caplog.at_level(logging.INFO):
        out = _turns(p, MESSAGES)
        p.queue_prefetch("where does orchid run and which port", session_id="sess_A")
    assert rec.calls == []
    assert "sess_A" in p._prefetch_cache  # planner-off queue_prefetch still caches
    assert not [r for r in caplog.records if "planner=" in r.getMessage()]
    assert GATEWAY in out[0]
    p.shutdown()


@pytest.mark.parametrize("caller", [
    Recorder("not json"),
    Recorder('{"queries": "x"}'),
    Recorder('{"queries": []}'),
    Recorder('{"queries": ["xyzzy aliens entirely unrelated"]}'),  # no gated hits
    Recorder(exc=RuntimeError("provider down")),
    Recorder('{"queries": ["Orchid port"]}', sleep=1.5),  # timeout (0.5 s)
], ids=["bad_json", "not_list", "empty", "no_hits", "exception", "timeout"])
def test_failures_fall_back_to_exact_planner_off_output(tmp_path, caller):
    expected = _baseline(tmp_path, "off")
    on = _provider(tmp_path / "on", enabled=True, caller=caller, planner_timeout=0.5)
    got = _turns(on, MESSAGES)
    assert got == expected
    assert caller.calls  # the planner really was tried
    on.shutdown()


def test_timeout_returns_within_deadline(tmp_path):
    rec = Recorder('{"queries": ["Orchid port"]}', sleep=3.0)
    p = _provider(tmp_path, enabled=True, caller=rec, planner_timeout=0.5)
    p.sync_turn(PREV_USER, PREV_ASST, session_id="sess_A")
    t0 = time.monotonic()
    block = p.prefetch("and fix it", session_id="sess_A")
    assert time.monotonic() - t0 < 1.5
    assert GATEWAY in block  # fallback = the plain query
    p.shutdown()


def test_ack_skips_planner_and_matches_planner_off(tmp_path):
    expected_off = _provider(tmp_path / "off", enabled=False)
    expected = _turns(expected_off, ["super, thanks", "Ok 👌"])
    rec = Recorder('{"queries": ["Orchid port"]}')
    on = _provider(tmp_path / "on", enabled=True, caller=rec)
    assert _turns(on, ["super, thanks", "Ok 👌"]) == expected
    assert rec.calls == []
    expected_off.shutdown()
    on.shutdown()


def test_planner_used_merges_round_robin_with_gate_and_dedup(tmp_path, caplog):
    rec = Recorder('{"queries": ["Orchid port 8080", "Photo archive"]}')
    p = _provider(tmp_path, enabled=True, caller=rec, prefetch_top_k=2)
    p.sync_turn(PREV_USER, PREV_ASST, session_id="sess_A")
    with caplog.at_level(logging.INFO):
        block = p.prefetch(FOLLOW_UP, session_id="sess_A")
    lines = [ln for ln in block.splitlines() if ln.startswith("- ")]
    assert len(lines) == 2
    assert "Orchid" in lines[0] and "Photo archive" in lines[1]  # rank 1 of each query, in order
    # previous turn reached the planner payload
    assert PREV_USER in rec.calls[0] and PREV_ASST in rec.calls[0]
    assert rec.calls[0].endswith(FOLLOW_UP)
    logs = [r.getMessage() for r in caplog.records if "planner=" in r.getMessage()]
    assert len(logs) == 1 and "planner=used" in logs[0] and "queries=2" in logs[0]
    # no message or query text in the log line
    assert "that one" not in logs[0] and "Orchid" not in logs[0] and "greenhouse" not in logs[0].lower()
    # dedup: the same facts are not injected again on the next turn
    block2 = p.prefetch(FOLLOW_UP, session_id="sess_A")
    assert "Orchid" not in block2 and "Photo archive" not in block2
    p.shutdown()


def test_planner_sends_the_configured_prompt(tmp_path):
    rec = Recorder('{"queries": ["Orchid port 8080"]}')
    p = _provider(tmp_path, enabled=True, caller=rec, owner_name="Alex", assistant_name="Robo")
    p.sync_turn(PREV_USER, PREV_ASST, session_id="sess_A")
    p.prefetch(FOLLOW_UP, session_id="sess_A")
    assert rec.instructions and rec.instructions[0] == ham._prompts.resolve_prompts(
        {"owner_name": "Alex", "assistant_name": "Robo"})["planner"]
    assert "Alex" in rec.instructions[0] and "Robo" in rec.instructions[0]
    p.shutdown()


def test_planner_not_used_outside_primary_context(tmp_path):
    rec = Recorder('{"queries": ["Orchid port"]}')
    p = _provider(tmp_path, enabled=True, caller=rec, context="cron")
    p.prefetch("where does orchid run and which port", session_id="sess_A")
    assert rec.calls == []
    p.shutdown()


def test_queue_prefetch_is_noop_with_planner_on(tmp_path):
    rec = Recorder('{"queries": ["Orchid port"]}')
    p = _provider(tmp_path, enabled=True, caller=rec)
    p.queue_prefetch("where does orchid run and which port", session_id="sess_A")
    assert p._prefetch_cache == {} and rec.calls == []
    p.shutdown()


def test_hung_planner_call_is_not_stacked(tmp_path):
    release = threading.Event()

    class Blocking(Recorder):
        def __call__(self, instructions, payload):
            self.calls.append(payload)
            release.wait(5)
            return '{"queries": ["Orchid port"]}'

    rec = Blocking()
    p = _provider(tmp_path, enabled=True, caller=rec, planner_timeout=0.5)
    p.sync_turn(PREV_USER, PREV_ASST, session_id="sess_A")
    first = p.prefetch("and fix it", session_id="sess_A")      # times out
    p._injected_recent.clear()
    second = p.prefetch("and fix it", session_id="sess_A")     # busy -> fallback
    assert len(rec.calls) == 1
    assert first == second and GATEWAY in first
    release.set()
    for _ in range(50):
        if p._planner_inflight == 0:
            break
        time.sleep(0.05)
    assert p._planner_inflight == 0
    p.shutdown()
