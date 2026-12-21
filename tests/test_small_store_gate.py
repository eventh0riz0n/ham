"""Injection gate in small stores.

BM25 term weights (IDF) grow with the log of the number of rows in the FTS
index, and the default prefetch_min_match was calibrated on a store of about
140 rows. With only a few facts every IDF is close to zero, so a fact that
clearly matched the question used to be found but gated out. These tests
pin the fix: the default gate works from the first facts on, unrelated
questions stay quiet, an explicit gate keeps its meaning, and stores at or
above the calibration size score exactly as before.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import sys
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
store_mod = sys.modules["_hermes_user_memory.ham.store"]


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


# Fictional fixtures. The question shares four of seven words with the
# relevant fact (cosine ~0.57 under FakeEmbedder): a clear match, but below
# the ~0.8 cosine the old scoring needed when BM25 contributes nothing.
RELEVANT = "The greenhouse sensor gateway restarts every night"
UNRELATED = "The library card expires in March"
QUESTION = "when does the greenhouse sensor gateway restart"
OFF_TOPIC = "what is the capital of australia"
OFF_TOPIC_2 = "recommend a good science fiction novel"

FILLER = [f"Filler note number {i} about topic{i} and item{i}" for i in range(200)]


def _provider(tmp_path, facts, **extra):
    cfg = {
        "db_path": str(tmp_path / "gate.db"),
        "embed_model": "test/nonexistent-model",
        "extract_enabled": False,
        **extra,
    }
    p = ham.HamMemoryProvider(config=cfg)
    p.initialize("sess_gate", hermes_home=str(tmp_path), platform="cli", agent_context="primary")
    p._store.embedder = FakeEmbedder()
    for text in facts:
        p._store.add_fact(text, kind="note")
    return p


def test_default_gate_injects_clear_match_in_two_fact_store(tmp_path):
    p = _provider(tmp_path, [RELEVANT, UNRELATED])  # default prefetch_min_match
    try:
        block = p.prefetch(QUESTION, session_id="sess_gate")
        assert RELEVANT in block
        assert UNRELATED not in block
    finally:
        p.shutdown()


@pytest.mark.parametrize("question", [OFF_TOPIC, OFF_TOPIC_2])
def test_default_gate_stays_quiet_on_unrelated_question(tmp_path, question):
    p = _provider(tmp_path, [RELEVANT, UNRELATED])
    try:
        assert p.prefetch(question, session_id="sess_gate") == ""
    finally:
        p.shutdown()


def test_explicit_min_match_keeps_its_meaning(tmp_path):
    strict = _provider(tmp_path / "strict", [RELEVANT, UNRELATED], prefetch_min_match=0.9)
    explicit_default = _provider(tmp_path / "half", [RELEVANT, UNRELATED], prefetch_min_match=0.5)
    try:
        # The gate compares against the same match_score `recall` reports.
        hit = next(r for r in strict._store.search(QUESTION, top_k=4, touch=False)
                   if r["text"] == RELEVANT)
        assert 0.5 <= hit["match_score"] < 0.9
        assert strict.prefetch(QUESTION, session_id="sess_gate") == ""
        assert RELEVANT in explicit_default.prefetch(QUESTION, session_id="sess_gate")
    finally:
        strict.shutdown()
        explicit_default.shutdown()


def test_bm25_reach_is_full_from_calibration_size():
    reach = store_mod.bm25_reach
    cal = store_mod.BM25_CALIBRATION_ROWS
    assert reach(0) == reach(1) == reach(2) == 0.0
    assert reach(cal) == reach(cal * 20) == 1.0
    values = [reach(n) for n in range(2, cal + 1)]
    assert values == sorted(values) and 0.0 < reach(10) < 1.0


def test_match_score_unchanged_at_calibration_size(tmp_path):
    s = store_mod.HamStore(tmp_path / "large.db", embed_model="fake")
    s.embedder = FakeEmbedder()
    try:
        s.add_fact(RELEVANT, kind="note")
        for text in FILLER[: store_mod.BM25_CALIBRATION_ROWS - 1]:
            s.add_fact(text, kind="note")
        results = s.search(QUESTION, top_k=4, touch=False)
        assert results
        for r in results:
            v, bm = r["score_parts"]["vector"], r["score_parts"]["bm25"]
            if v is None:
                assert r["match_score"] == pytest.approx(bm, abs=1e-3)
            else:  # the pre-3.0.1 formula, unchanged
                assert r["match_score"] == pytest.approx((0.5 * max(0.0, v) + 0.3 * bm) / 0.8, abs=1e-3)
    finally:
        s.close()


def test_superseded_rows_count_toward_index_size(tmp_path):
    """BM25 scores over every indexed row, history included, so the
    correction follows index rows, not active facts."""
    s = store_mod.HamStore(tmp_path / "hist.db", embed_model="fake")
    s.embedder = FakeEmbedder()
    try:
        fid = s.add_fact(RELEVANT, kind="note")
        for text in FILLER[: store_mod.BM25_CALIBRATION_ROWS]:
            s.invalidate(s.add_fact(text, kind="note"))
        hit = next(r for r in s.search(QUESTION, top_k=4, touch=False) if r["id"] == fid)
        v, bm = hit["score_parts"]["vector"], hit["score_parts"]["bm25"]
        assert hit["match_score"] == pytest.approx((0.5 * v + 0.3 * bm) / 0.8, abs=1e-3)
    finally:
        s.close()
