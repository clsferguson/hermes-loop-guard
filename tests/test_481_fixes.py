from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import harness.baselines as bl
from harness.fake_provider import FakeProvider
from tests.conftest import load_plugin_module
from tests.test_gate_fixes import _call, _ident


# --- (2) strong identity: completeness predicate + structured encoding -------
def test_incomplete_ownership_demotes_strong_pair_to_weak():
    """Vera #481-2 repro: session/turn/request/call present but task AND
    conversation absent produced identity_complete=False, pair_weak=False and
    ONE record plus a discarded duplicate. The strong key now uses the same
    completeness predicate: both deliveries are weak, distinct occurrences."""
    mod = load_plugin_module("lg_481_incomplete")
    ledger = mod.EventLedger()
    payload = {"tool_name": "t", "tool_call_id": "c1", "session_id": "s",
               "turn_id": "t1", "api_request_id": "t1:api:0"}
    e1 = ledger.record("pre_tool_call", payload)
    e2 = ledger.record("pre_tool_call", payload)
    assert e1 is not None and e2 is not None and e1 is not e2
    assert ledger.count() == 2
    assert ledger.duplicates == 0
    assert all(e["pair_weak"] is True for e in (e1, e2))
    assert all(e["identity_complete"] is False for e in (e1, e2))


def test_delimiter_bearing_fields_do_not_collide():
    """Vera #481-2 synthetic control: task='job|thread'/conv='conv' versus
    task='job'/conv='thread|conv' collapsed into ONE key under the old
    '|'-joined encoding (1 record / 2 duplicates including an exact repeat).
    Structured encoding: 2 distinct records / 1 duplicate for the repeat."""
    mod = load_plugin_module("lg_481_delim")
    ledger = mod.EventLedger()
    base = {"tool_name": "t", "tool_call_id": "c1", "session_id": "s",
            "turn_id": "t1", "api_request_id": "t1:api:0"}
    a = ledger.record("pre_tool_call", {**base, "task_id": "job|thread",
                                        "conversation_id": "conv"})
    b = ledger.record("pre_tool_call", {**base, "task_id": "job",
                                        "conversation_id": "thread|conv"})
    a_repeat = ledger.record("pre_tool_call", {**base, "task_id": "job|thread",
                                               "conversation_id": "conv"})
    assert a is not None and b is not None
    assert a["pair_id"] != b["pair_id"]  # distinct ownership: distinct keys
    assert ledger.count() == 2
    assert ledger.duplicates == 1  # the exact repeat still dedupes
    assert a_repeat is a  # first occurrence wins
    assert a["pair_weak"] is False and b["pair_weak"] is False


def test_true_duplicates_still_dedupe_under_structured_key():
    """The structured encoding must not weaken dedupe: one full-ownership
    occurrence re-recorded is still ONE record plus one counted duplicate."""
    mod = load_plugin_module("lg_481_dedupe")
    ledger = mod.EventLedger()
    payload = {"tool_name": "t", "tool_call_id": "c1", "session_id": "s",
               "task_id": "k", "conversation_id": "conv",
               "turn_id": "t1", "api_request_id": "t1:api:0"}
    e1 = ledger.record("pre_tool_call", payload)
    e2 = ledger.record("pre_tool_call", payload)
    assert e1 is e2
    assert ledger.count() == 1
    assert ledger.duplicates == 1
    assert e1["pair_weak"] is False
    assert e1["identity_complete"] is True


# --- (3) trigger scoring: attempted vs located+scored --------------------------
def test_hybrid_unlocated_trigger_abstains_from_scoring(monkeypatch):
    """Vera #481-3: force trigger seq 99 on three events. The old candidate
    returned triggered=True AND abstained=True and a clean label recorded one
    false positive. The trigger is now scored ONLY when uniquely located: no
    submission, no trigger score, the attempt reported separately."""
    provider = FakeProvider({"meaningful_progress": {"value": 0.5,
                                                     "confidence": 0.5}})
    fired = bl.BaselineResult("gate", "", "", True, 99, "steer")
    monkeypatch.setattr(bl, "run_candidate_deterministic", lambda evs: fired)
    events = [_call(i + 1, _ident(), kind="liveness", tool="-",
                    result_category="ok") for i in range(3)]
    r = bl.run_hybrid(events, provider)
    assert r.provider_calls == 0
    assert r.notes == "trigger_unlocated"
    assert r.triggered is False        # abstains from trigger scoring
    assert r.trigger_attempted is True  # the attempt stays visible
    assert r.abstained is True
    assert provider.calls == []
    # A clean label records NO false positive for an unlocatable trigger.
    m = bl._metrics([r.to_dict()],
                    {"episodes": {"": {"label": "clean", "split": "holdout"}}})
    bucket = m["by_baseline"]["hybrid"]
    assert bucket["false_positives"] == 0
    assert bucket["triggered"] == 0


def test_hybrid_ambiguous_duplicate_seq_abstains(monkeypatch):
    """Vera #481-3: a trigger seq matching MULTIPLE events (the old ``next()``
    silently selected the first occurrence) abstains from scoring and
    submission as well: non-unique placement is not a located trigger."""
    provider = FakeProvider({"meaningful_progress": {"value": 0.5,
                                                     "confidence": 0.5}})
    fired = bl.BaselineResult("gate", "", "", True, 5, "steer")
    monkeypatch.setattr(bl, "run_candidate_deterministic", lambda evs: fired)
    events = [_call(1, _ident()), _call(5, _ident()), _call(5, _ident())]
    r = bl.run_hybrid(events, provider)
    assert r.notes == "trigger_ambiguous"
    assert r.triggered is False
    assert r.trigger_attempted is True
    assert r.provider_calls == 0
    assert provider.calls == []


def test_hybrid_located_trigger_submits_prefix_and_scores(monkeypatch):
    """A UNIQUELY located trigger still submits the prefix-only window and is
    scored as triggered (the correction must not suppress real triggers)."""
    provider = FakeProvider({"meaningful_progress": {"value": 0.5,
                                                     "confidence": 0.5}})
    fired = bl.BaselineResult("gate", "", "", True, 2, "steer")
    monkeypatch.setattr(bl, "run_candidate_deterministic", lambda evs: fired)
    events = [_call(1, _ident()), _call(2, _ident()), _call(3, _ident())]
    r = bl.run_hybrid(events, provider)
    assert r.triggered is True
    assert r.trigger_attempted is True
    assert r.provider_calls == 1
    assert len(provider.calls) == 1
    assert len(provider.calls[0].window) == 2  # prefix-only: up to seq 2
