"""HAM must work on a stock Hermes host.

The host's auxiliary client (``agent.auxiliary_client.call_llm``) takes a
fixed set of keyword arguments. Per-call fallback control (``allow_fallback``)
is not part of it on every host, so HAM may pass it only where it exists.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from test_ham_v2 import extract_mod, ham

cards = ham._cards


def _reply(text='{"operations": []}'):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=None)


def _stock_host(seen):
    """call_llm with the stock keyword-only signature: unknown keywords raise."""
    def call_llm(task=None, *, provider=None, model=None, base_url=None, api_key=None,
                 main_runtime=None, messages, temperature=None, max_tokens=None, tools=None,
                 timeout=None, extra_body=None, reasoning_config=None, extra_headers=None,
                 api_mode=None, stream=False, stream_options=None, route_info=None,
                 latency_info=None):
        seen.append({"task": task, "provider": provider, "model": model,
                     "reasoning_config": reasoning_config})
        return _reply()
    return call_llm


def _host_with_fallback_control(seen):
    def call_llm(task=None, *, provider=None, model=None, messages, temperature=None,
                 max_tokens=None, timeout=None, extra_body=None, reasoning_config=None,
                 allow_fallback=True):
        seen.append({"allow_fallback": allow_fallback})
        return _reply()
    return call_llm


CALLERS = {
    "extract": lambda: extract_mod.default_llm_caller("provider-x", "model-y", "high"),
    "planner": lambda: ham.planner_llm_caller("provider-x", "model-y"),
    "review": lambda: cards.review_llm_caller("provider-x", "model-y", "high"),
}


@pytest.mark.parametrize("name", sorted(CALLERS))
def test_llm_steps_run_on_a_host_without_fallback_control(monkeypatch, name):
    from agent import auxiliary_client
    seen = []
    monkeypatch.setattr(auxiliary_client, "call_llm", _stock_host(seen))

    result = CALLERS[name]()("instructions", "payload")

    text = result[0] if isinstance(result, tuple) else result
    assert text == '{"operations": []}'
    assert seen[0]["provider"] == "provider-x" and seen[0]["model"] == "model-y"


@pytest.mark.parametrize("name", sorted(CALLERS))
def test_fallback_is_disabled_where_the_host_supports_it(monkeypatch, name):
    from agent import auxiliary_client
    seen = []
    monkeypatch.setattr(auxiliary_client, "call_llm", _host_with_fallback_control(seen))

    CALLERS[name]()("instructions", "payload")

    assert seen == [{"allow_fallback": False}]


def test_extract_allow_fallback_is_forwarded_and_the_route_log_is_honest(monkeypatch, caplog):
    from agent import auxiliary_client
    seen = []
    monkeypatch.setattr(auxiliary_client, "call_llm", _host_with_fallback_control(seen))
    with caplog.at_level(logging.INFO, logger=extract_mod.__name__):
        extract_mod.default_llm_caller("p", "m", "", True)("instructions", "payload")
    assert seen == [{"allow_fallback": True}] and "fallback=enabled" in caplog.text

    caplog.clear()
    monkeypatch.setattr(auxiliary_client, "call_llm", _stock_host([]))
    with caplog.at_level(logging.INFO, logger=extract_mod.__name__):
        extract_mod.default_llm_caller("p", "m", "", False)("instructions", "payload")
    assert "fallback=host-default" in caplog.text
