"""The turn buffer must not lose turns around an extraction journal write.

No database, model or network: the store is a fake whose journal write can
run a callback (a concurrent sync_turn) or fail.
"""

from __future__ import annotations

import pytest

from test_ham_v2 import ham

FIRST = ("first question", "first answer")
LATER = ("later question", "later answer")


class JournalStore:
    """Minimal stand-in for HamStore's journal; `during_enqueue` runs mid-write."""

    def __init__(self, during_enqueue=None, fail=False):
        self.during_enqueue = during_enqueue
        self.fail = fail
        self.journal = []

    def enqueue_extraction(self, marker, session_id, turns):
        if self.during_enqueue:
            self.during_enqueue()
        if self.fail:
            raise OSError("journal unavailable")
        self.journal.append([tuple(t) for t in turns])
        return True

    def claim_pending_extraction(self, marker=None):
        return {"marker": marker, "session_id": "sess_A", "turns": self.journal[-1]}

    def close(self):
        pass


def _provider(store):
    provider = ham.HamMemoryProvider(config={"extract_enabled": True})
    provider._session_id = "sess_A"
    provider._store = store
    return provider


def test_turn_appended_while_a_batch_is_journaled_is_not_lost():
    store = JournalStore()
    provider = _provider(store)
    # A concurrent sync_turn lands between taking the batch and the journal write.
    store.during_enqueue = lambda: provider.sync_turn(*LATER, session_id="sess_A")
    provider.sync_turn(*FIRST, session_id="sess_A")

    item, _ = provider._claim_extraction("sess_A")

    assert item is not None
    assert store.journal == [[FIRST]]                      # only the taken batch was written
    assert provider._turn_buffer.get("sess_A") == [LATER]  # the later turn is still buffered

    # The later turn reaches the journal with the next extraction.
    store.during_enqueue = None
    provider._claim_extraction("sess_A")
    assert store.journal == [[FIRST], [LATER]]
    assert not provider._turn_buffer.get("sess_A")


def test_failed_journal_write_puts_the_batch_back_before_later_turns():
    store = JournalStore(fail=True)
    provider = _provider(store)
    store.during_enqueue = lambda: provider.sync_turn(*LATER, session_id="sess_A")
    provider.sync_turn(*FIRST, session_id="sess_A")

    with pytest.raises(OSError):
        provider._claim_extraction("sess_A")

    assert store.journal == []
    assert provider._turn_buffer.get("sess_A") == [FIRST, LATER]  # nothing lost, order kept

    # Once the journal works again the whole buffer is written exactly once.
    store.fail = False
    store.during_enqueue = None
    provider._claim_extraction("sess_A")
    assert store.journal == [[FIRST, LATER]]
    assert not provider._turn_buffer.get("sess_A")


def test_already_extracted_batch_stays_buffered():
    store = JournalStore()
    provider = _provider(store)
    provider.sync_turn(*FIRST, session_id="sess_A")
    item, _ = provider._claim_extraction("sess_A", clear=False)
    provider._extracted_sessions.add(item["marker"])

    item, skipped = provider._claim_extraction("sess_A")

    assert item is None and skipped["skipped_reason"] == "already extracted"
    assert provider._turn_buffer.get("sess_A") == [FIRST]
    assert len(store.journal) == 1
