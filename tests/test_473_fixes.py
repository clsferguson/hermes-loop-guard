from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import harness.baselines as bl
from harness.fake_provider import FakeProvider
from harness.isolation import NetworkGuard
from tests.conftest import installed_workspace, load_plugin_module
from tests.test_gate_fixes import _call, _ident, _simulate_runtime
from tests.test_plugin_registration import FakeCtx


# --- (1) observe surface registration -----------------------------------------
def test_pre_tool_call_registered_with_observe_phase():
    """The pinned fail-open surface: pre_tool_call is registered with
    sdk_phase="observe" (the dispatcher's _fails_closed exemption); the
    post/session hooks carry no phase."""
    mod = load_plugin_module("lg_473_phase")

    class PhaseCtx(FakeCtx):
        def __init__(self):
            super().__init__({"loop_guard.enabled": True})
            self.phases: dict = {}

        def register_hook(self, name, cb, **kw):
            self.phases[name] = kw.get("sdk_phase")
            return super().register_hook(name, cb, **kw)

    ctx = PhaseCtx()
    mod.register(ctx)
    assert sorted(ctx.hooks) == ["on_session_end", "post_tool_call",
                                 "pre_tool_call"]
    assert ctx.phases["pre_tool_call"] == "observe"
    assert ctx.phases["post_tool_call"] is None
    assert ctx.phases["on_session_end"] is None


def test_observe_phase_typed_event_shape_records_identity():
    """The typed SDK delivery shape — callback(event, session_id) with a
    ToolProposed-like event — records the same sanitized identity as the
    kwargs shape."""
    mod = load_plugin_module("lg_473_typed")

    class Event:
        tool_name = "terminal"
        args = {"command": "ls"}
        task_id = "k"
        session_id = "s"
        tool_call_id = "c1"
        turn_id = "t1"
        api_request_id = "t1:api:0"
        conversation_id = "conv"

    ctx = FakeCtx({"loop_guard.enabled": True})
    mod.register(ctx)
    out = ctx.hooks["pre_tool_call"](Event(), "s")
    assert out is None
    evs = list(ctx.loop_guard_ledger.events())
    assert len(evs) == 1
    assert evs[0]["identity"]["session_id"] == "s"
    assert evs[0]["identity"]["api_request_id"] == "t1:api:0"
    assert evs[0]["identity_complete"] is True


# --- (2) request-scoped occurrence identity ------------------------------------
def test_request_reuse_records_every_occurrence():
    """Vera #473 finding 2 repro: the same provider call id in two API
    requests within one session/turn, plus a second session as control —
    expected 6 pre/post records, the old key returned 4 with 2 duplicates."""
    mod = load_plugin_module("lg_473_reuse")
    ledger = mod.EventLedger()
    recorded = []
    for session, turn, req in (("s1", "t1", "t1:api:0"),
                               ("s1", "t1", "t1:api:1"),
                               ("s2", "t2", "t2:api:0")):
        for hook in ("pre_tool_call", "post_tool_call"):
            recorded.append(ledger.record(
                hook, {"tool_name": "t", "tool_call_id": "shared",
                       "session_id": session, "task_id": "k",
                       "turn_id": turn, "api_request_id": req}))
    assert all(e is not None for e in recorded)
    assert ledger.count() == 6
    assert ledger.duplicates == 0
    assert len({e["pair_id"] for e in recorded}) == 6
    assert all(e["pair_weak"] is False for e in recorded)


def test_missing_request_id_abstains_from_correlation():
    """Occurrence identity not provable (no api_request_id): every repeat is
    a weak, distinct occurrence — never a false dedupe."""
    mod = load_plugin_module("lg_473_weakreq")
    ledger = mod.EventLedger()
    e1 = ledger.record("pre_tool_call",
                       {"tool_name": "t", "tool_call_id": "shared",
                        "session_id": "s", "task_id": "k", "turn_id": "t1"})
    e2 = ledger.record("pre_tool_call",
                       {"tool_name": "t", "tool_call_id": "shared",
                        "session_id": "s", "task_id": "k", "turn_id": "t1"})
    assert e1 is not None and e2 is not None and e1 is not e2
    assert ledger.count() == 2 and ledger.duplicates == 0
    assert e1["pair_weak"] is True and e2["pair_weak"] is True


def test_turn_unproven_finalization_abstains():
    """Vera #473 finding 2 repro: a session-only finalizer deleted BOTH
    turns. Expiry now requires turn placement; an unproven finalization
    abstains and is counted."""
    mod = load_plugin_module("lg_473_turnunproven")
    ledger = mod.EventLedger()
    for turn in ("1", "2"):
        ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": f"a{turn}",
                                        "session_id": "s", "task_id": "k",
                                        "turn_id": turn})
    expired = ledger.end_session(session_id="s", task_id="k")
    assert expired == 0
    assert ledger.finalizations_turn_unproven == 1
    assert ledger.count() == 2
    # With placement proven, only the ending turn expires.
    expired = ledger.end_session(session_id="s", task_id="k", turn_id="1")
    assert expired == 1
    assert ledger.count() == 1


# --- (3) replay honesty ---------------------------------------------------------
def test_uncertain_outcome_never_fabricates_success(monkeypatch):
    """Vera #473 finding 3 repro: pending/unknown outcomes are not proven
    completions — after_call is skipped for them, so no invented success
    clears the failure streak."""
    from tests.test_phase2a import _FakeConfig, _FakeDecision
    spy_calls: list = []

    class SpyController:
        def __init__(self, config=None):
            pass

        def before_call(self, tool, args):
            return _FakeDecision("allow", True)

        def after_call(self, tool, args, result, failed=None):
            spy_calls.append(failed)
            return _FakeDecision("allow", True)

        def reset_for_turn(self):
            pass

    monkeypatch.setattr(bl, "_native_controller_class",
                        lambda src: (SpyController, _FakeConfig))
    ident = _ident()
    events = [_call(i + 1, ident, result_category="denied") for i in range(3)]
    events.append(_call(4, ident, result_category="pending"))
    events.append(_call(5, ident, result_category="unknown"))
    events.append(_call(6, ident, result_category="denied"))
    r = bl.run_native_guardrails(events, hermes_src="/nonexistent")
    unresolved = [e for e in r.per_event if e.get("unresolved")]
    assert len(unresolved) == 2
    assert all(e["post"] is None for e in unresolved)
    # 4 known outcomes -> 4 after_calls (all failed=True); the 2 uncertain
    # ones are skipped, never passed as a fabricated success.
    assert len(spy_calls) == 4
    assert spy_calls == [True, True, True, True]


def test_unresolved_outcome_keeps_escalation_real_controller(monkeypatch):
    """Vera's exact repro against the REAL installed controller: four known
    identical failures, one unresolved outcome, then two known failures. The
    fabricated-success replay ends ``warn`` (the invented result cleared the
    streak); omitting it ends ``steer`` — strictly stronger."""
    src = installed_workspace()
    if src is None:
        pytest.skip("installed Hermes workspace not found")
    ident = _ident()
    events = [_call(i + 1, ident, tool="terminal", target_alias="build",
                    result_category="error") for i in range(4)]
    events.append(_call(5, ident, tool="terminal", target_alias="build",
                        result_category="pending"))
    events.extend([_call(6, ident, tool="terminal", target_alias="build",
                         result_category="error"),
                   _call(7, ident, tool="terminal", target_alias="build",
                         result_category="error")])
    with NetworkGuard():
        replay = bl.run_native_guardrails(events, hermes_src=src)
        runtime_true = _simulate_runtime(events, src)
        # Fabricated-success variant: treat the unresolved outcome as a known
        # success (the OLD after_call(failed=False) behaviour).
        monkeypatch.setattr(bl, "_KNOWN_OUTCOMES",
                            bl._KNOWN_OUTCOMES + ("pending",))
        fabricated = bl.run_native_guardrails(events, hermes_src=src)
    decisions = [e["decision"] for e in replay.per_event]
    assert decisions == runtime_true
    assert replay.per_event[4]["unresolved"] is True
    assert replay.per_event[4]["post"] is None
    fabricated_decisions = [e["decision"] for e in fabricated.per_event]
    assert decisions[-1] == "steer"
    assert fabricated_decisions[-1] == "warn"
    assert decisions != fabricated_decisions  # the unresolved event matters


def test_unplaced_episodes_are_uncovered_not_missed():
    """Vera #473 finding 3: per-event missing identity said abstain but the
    episode entered misses. Coverage gaps now report their own denominator."""
    res = [bl.BaselineResult("native_guardrails", "e1", "holdout", False, None,
                             "none", unplaced=3).to_dict()]
    expected = {"episodes": {"e1": {"label": "loop", "split": "holdout"}}}
    m = bl._metrics(res, expected)
    b = m["by_baseline"]["native_guardrails"]
    assert b["missed_loops"] == 0
    assert b["uncovered_loops"] == 1
    assert b["unplaced_events"] == 3
    # A fully placed silent loop still counts as a miss.
    res2 = [bl.BaselineResult("native_guardrails", "e2", "holdout", False, None,
                              "none", unplaced=0).to_dict()]
    m2 = bl._metrics(res2, {"episodes": {"e2": {"label": "loop",
                                                "split": "holdout"}}})
    assert m2["by_baseline"]["native_guardrails"]["missed_loops"] == 1


def test_hybrid_unlocatable_trigger_submits_no_window(monkeypatch):
    """Vera #473 finding 3: a missing/unmatched trigger sequence still sent
    the whole episode to the fake provider. It now submits nothing."""
    provider = FakeProvider({"meaningful_progress": {"value": 0.5,
                                                     "confidence": 0.5}})
    fired = bl.BaselineResult("gate", "", "", True, 99, "steer")
    monkeypatch.setattr(bl, "run_candidate_deterministic", lambda evs: fired)
    events = [_call(i + 1, _ident(), kind="liveness", tool="-",
                    result_category="ok") for i in range(3)]
    r = bl.run_hybrid(events, provider)
    assert r.provider_calls == 0
    assert r.notes == "trigger_unlocated"
    assert r.abstained is True
    assert provider.calls == []
