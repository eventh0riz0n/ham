"""Only the primary conversation is buffered and extracted.

Cron, subagent and memory-flush runs must never write facts automatically.
A host may mark the flush helper only through ``platform="flush"``.
"""

from unittest.mock import MagicMock

import pytest

from test_ham_v2 import ham


@pytest.mark.parametrize("platform,context,expected", [
    ("cli", "primary", "primary"),
    ("gateway", "primary", "primary"),
    ("gateway", None, "primary"),          # agent_context not passed at all
    ("subagent", "subagent", "subagent"),
    ("cron", "cron", "cron"),
    ("flush", "primary", "flush"),
    ("flush", None, "flush"),
    ("flush", "checkpoint", "checkpoint"),  # an explicit context always wins
])
def test_context_controls_automatic_writes(monkeypatch, tmp_path, platform, context, expected):
    store = MagicMock()
    store.claim_pending_extraction.return_value = None
    monkeypatch.setattr(ham, "HamStore", MagicMock(return_value=store))
    monkeypatch.setattr(ham.threading, "Thread", MagicMock())
    provider = ham.HamMemoryProvider(config={})
    kwargs = {"platform": platform, "hermes_home": str(tmp_path)}
    if context is not None:
        kwargs["agent_context"] = context
    provider.initialize("session", **kwargs)
    try:
        assert provider._agent_context == expected
        provider.sync_turn("question", "answer")
        assert bool(provider._turn_buffer) == (expected == "primary")
        messages = [{"role": "user", "content": "question"},
                    {"role": "assistant", "content": "answer"}]
        provider.on_pre_compress(messages)
        provider.on_session_end(messages)
        assert store.enqueue_extraction.called == (expected == "primary")
    finally:
        provider.shutdown()
