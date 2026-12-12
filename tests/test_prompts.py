"""Tests for the customization surface: prompts.py, owner/assistant names,
prompt overrides, and the documented configuration keys."""

from __future__ import annotations

import importlib.util
import json
import logging
import re

import pytest

from test_planner import PLUGIN_DIR, ham

prompts = ham._prompts
extract_mod = ham._extract

NAMES = {"owner_name": "Alex", "assistant_name": "Robo"}


@pytest.mark.parametrize("key", prompts.PROMPT_KEYS)
def test_every_prompt_renders_owner_and_assistant(key):
    rendered = prompts.resolve_prompts(NAMES)[key]
    assert "Alex" in rendered and "Robo" in rendered
    assert "{owner}" not in rendered and "{assistant}" not in rendered


@pytest.mark.parametrize("key", prompts.PROMPT_KEYS)
def test_defaults_are_generic(key):
    template = prompts.DEFAULT_PROMPTS[key]
    # The only placeholders are {owner} and {assistant}; JSON braces stay verbatim.
    assert set(re.findall(r"\{([a-z_]+)\}", template)) == {"owner", "assistant"}
    rendered = prompts.resolve_prompts({})[key]
    assert rendered == prompts.fill(template, "the user", "the assistant")
    assert "the user" in rendered and "the assistant" in rendered
    # Plain English defaults: no names, places or other language content.
    assert template.isascii()


def test_fold_lowercases_and_strips_diacritics():
    assert prompts.fold("Cr\u00e8me BR\u00dbL\u00c9E") == "creme brulee"
    # Letters without a Unicode decomposition are mapped by hand.
    assert prompts.fold("Stra\u00dfe S\u00d8nderg\u00e5rd") == "strasse sondergard"
    assert prompts.fold(None) == ""
    assert all(w == prompts.fold(w) for w in prompts.ACK_WORDS | prompts.STOPWORDS)


def test_blank_names_fall_back_to_defaults():
    rendered = prompts.resolve_prompts({"owner_name": "  ", "assistant_name": None})
    assert rendered == prompts.resolve_prompts({})


def test_prompt_override_is_applied_with_placeholders():
    cfg = dict(NAMES, prompts={"planner": 'Find memory for {owner} via {assistant}. {"queries": []}'})
    rendered = prompts.resolve_prompts(cfg)
    assert rendered["planner"] == 'Find memory for Alex via Robo. {"queries": []}'
    for key in ("extract", "alias", "review"):                 # others keep the default
        assert rendered[key] == prompts.resolve_prompts(NAMES)[key]


def test_unknown_or_invalid_overrides_are_ignored_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        rendered = prompts.resolve_prompts({"prompts": {"planer": "typo", "alias": 7, "review": ""}})
    assert rendered == prompts.resolve_prompts({})
    assert "unknown prompts key 'planer'" in caplog.text
    assert "prompts.alias" in caplog.text and "prompts.review" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert prompts.resolve_prompts({"prompts": "not a mapping"}) == prompts.resolve_prompts({})
    assert "must be a mapping" in caplog.text


def test_extract_prompt_quotes_the_enforced_limits():
    assert f"Max {extract_mod.MAX_FACT_CHARS} chars" in prompts.EXTRACT
    assert f"At most {extract_mod.MAX_OPS} operations" in prompts.EXTRACT


def test_provider_sends_configured_extract_and_alias_prompts(tmp_path, monkeypatch):
    seen = []

    def fake_caller(*route):
        def _c(instructions, payload):
            seen.append(instructions)
            if "SEARCH ALIASES" in instructions or instructions.startswith("ALIAS"):
                return json.dumps({"aliases": {}})
            return json.dumps({"operations": [
                {"op": "add", "text": "Alex prefers short answers", "kind": "user_pref"}],
                "session_summary": None})
        return _c

    monkeypatch.setattr(extract_mod, "default_llm_caller", fake_caller)
    cfg = dict(NAMES, db_path=str(tmp_path / "p.db"), embed_model="test/nonexistent-model",
               alias_expansion=True, prompts={"alias": "ALIAS terms for {owner}"})
    p = ham.HamMemoryProvider(config=cfg)
    p.initialize("sess_A", hermes_home=str(tmp_path), agent_context="primary")
    from test_planner import FakeEmbedder
    p._store.embedder = FakeEmbedder()
    long = "service Foo listens on port 8080 and Alex wants it documented " * 3
    p.sync_turn(long, "Noted: service Foo listens on port 8080. " * 3, session_id="sess_A")
    p.sync_turn(long, "Documented the port of service Foo. " * 3, session_id="sess_A")
    p.on_session_end([])
    p.shutdown()
    assert seen[0] == prompts.resolve_prompts(NAMES)["extract"]
    assert "Alex" in seen[0] and "Robo" in seen[0]
    assert seen[1] == "ALIAS terms for Alex"


def test_owner_route_name_everywhere():
    cards = ham._cards
    assert cards.ROUTES == ("auto", "owner", "skip")
    assert cards.housekeeping_route("contradiction", "high", True) == "owner"
    script = (PLUGIN_DIR / "scripts" / "ham-nightly-review.py").read_text(encoding="utf-8")
    assert 'it["route"] == "owner"' in script


def _load_review_script(monkeypatch, tmp_path, **env):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HAM_REVIEW_BACKUPS", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location(
        "ham_nightly_review_script", PLUGIN_DIR / "scripts" / "ham-nightly-review.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_review_script_defaults_are_generic(monkeypatch, tmp_path):
    mod = _load_review_script(monkeypatch, tmp_path)
    assert mod.BACKUPS == tmp_path / "backups" / "ham-nightly-review"
    assert mod._review_route({}) == ("", "", "")
    assert mod._review_route({"extract_provider": "p", "extract_model": "m",
                              "extract_reasoning_effort": "low"}) == ("p", "m", "low")
    assert mod._review_route({"extract_provider": "p", "review_provider": "rp",
                              "review_model": "rm", "review_reasoning_effort": "high"}) == ("rp", "rm", "high")
    db, side = mod._paths({})
    assert db == tmp_path / "memory" / "ham_v2.db" and side == tmp_path / "memory" / "ham_cards.db"
    override = _load_review_script(monkeypatch, tmp_path, HAM_REVIEW_BACKUPS=str(tmp_path / "bk"))
    assert override.BACKUPS == tmp_path / "bk"


def test_readme_documents_every_config_key():
    readme = (PLUGIN_DIR / "README.md").read_text(encoding="utf-8")
    keys = [item["key"] for item in ham.HamMemoryProvider(config={}).get_config_schema()]
    for key in keys + ["prompts", "ack_words", "extra_stopwords"]:
        assert f"`{key}`" in readme, key
    assert "Adapt HAM to your agent" in readme
