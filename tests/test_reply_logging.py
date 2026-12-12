"""A malformed model reply must never reach the log.

Replies are built from conversation and memory content, so the log may carry
only an error category and the reply length.
"""

from __future__ import annotations

import logging

import pytest

from test_ham_v2 import extract_mod


class _Facts:
    def search(self, *args, **kwargs):
        return []


TURNS = [("please remember the deployment port " * 4, "noted, the port is recorded " * 4)] * 2
MARKER = "PRIVATE-REPLY-MARKER"


@pytest.mark.parametrize("reply,category", [
    (MARKER + " sorry, I cannot produce JSON for this conversation", "not_json"),
    ('["' + MARKER + '"]', "not_json_object"),
    ('{"operations": [{"op": "add", "text": "' + MARKER, "not_json"),
    ("", "empty_reply"),
    ("{}", "empty_object"),
])
def test_malformed_reply_is_logged_by_category_and_length_only(caplog, reply, category):
    with caplog.at_level(logging.DEBUG, logger=extract_mod.__name__):
        report = extract_mod.extract_and_reconcile(
            _Facts(), TURNS, session_id="s", llm_caller=lambda i, p: reply)

    assert not report["ran"] and report["skipped_reason"] == "unparseable LLM output"
    assert MARKER not in caplog.text
    assert "cannot produce" not in caplog.text
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [
        f"HAM extraction: unparseable model reply (category={category}, length={len(reply)})"]
