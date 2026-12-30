from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import harness.baselines as bl
from harness.baselines import load_expected, load_fixture, validate_inputs
from harness.fake_provider import FakeProvider
from harness.isolation import NetworkGuard
from tests.conftest import installed_workspace, load_plugin_module
from tests.test_phase2a import _FakeConfig, _FakeController
from tests.test_plugin_registration import FakeCtx


@pytest.fixture(scope="module")
def hermes_src():
    src = installed_workspace()
    if src is None:
        pytest.skip("installed Hermes workspace not found")
    return src


def _ctx(config=None, profile="p"):
    return FakeCtx(config)


def _ident(session="s", turn=1, run=1, worker="w"):
    return {"profile": "p", "session": session, "turn": turn, "run": run,
            "worker": worker, "role": "owner"}


def _call(seq, ident=None, **kw):
    ev = {"seq": seq, "kind": "tool_call", "tool": "t", "target_alias": "x",
          "args_variant": 0, "result_category": "denied"}
    ev["identity"] = _ident() if ident is None else ident
    ev.update(kw)
    return ev


# --- (1) observation never vetoes ---------------------------------------------
def test_disabled_registers_no_hooks_at_all():
    mod = load_plugin_module("lg_no_hooks_disabled")
    ctx = _ctx({})
    mod.register(ctx)
    # True opt-out: the dispatcher never invokes loop-guard, so observation
    # cannot veto even on a callback timeout.
    assert ctx.hooks == {}
    assert ctx.loop_guard_ledger.count() == 0
    assert ctx.loop_guard_status["mode"] == "disabled"


def test_admission_never_waits_under_contention():
    """Vera finding 1: the old bounded lock wait (50 ms default, 5 s config)
    could outlive a small supported callback timeout and the core would fail
    CLOSED with a synthetic block. Admission is now non-blocking."""
    mod = load_plugin_module("lg_nowait")
    ledger = mod.EventLedger(lock_timeout_s=5.0)  # configured max wait: 5 s
    ledger._lock.acquire()  # simulate a wedged holder
    try:
        t0 = time.monotonic()
        out = ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c"})
        elapsed = time.monotonic() - t0
        assert out is None
        assert ledger.dropped_contention == 1
        assert elapsed < 1.0  # no 5 s wait: the drop is immediate and counted
    finally:
        ledger._lock.release()


def test_pre_hook_returns_none_under_contention():
    """The real hook shape under a held ledger lock returns no directive and
    counts the drop — observation never blocks the protected path."""
    mod = load_plugin_module("lg_contention_hook")
    ctx = _ctx({"loop_guard.enabled": True})
    mod.register(ctx)
    ledger = ctx.loop_guard_ledger
    ledger._lock.acquire()
    try:
        out = ctx.hooks["pre_tool_call"](tool_name="t", args={"a": 1},
                                         session_id="s", task_id="k",
                                         tool_call_id="c", turn_id="t1")
        assert out is None
        assert ledger.dropped_contention == 1
    finally:
        ledger._lock.release()


def test_window_computed_only_for_needs_window_policies():
    """The observe hot path skips the window scan/sort unless the policy
    declares ``needs_window`` (NullPolicy abstains without looking)."""
    mod = load_plugin_module("lg_window_gate")
    assert mod.NullPolicy.needs_window is False

    seen = {}

    class SilentPolicy:
        name = "silent"
        needs_window = False

        def decide(self, window, context):
            seen["silent"] = window == []
            return None

    class RecordingPolicy:
        name = "recording"
        needs_window = True

        def decide(self, window, context):
            seen["recording"] = len(window)
            return None

    real_null = mod.NullPolicy
    try:
        mod.NullPolicy = SilentPolicy
        ctx = _ctx({"loop_guard.enabled": True})
        mod.register(ctx)
        ctx.hooks["pre_tool_call"](tool_name="t", args={"a": 1}, session_id="s",
                                   task_id="k", tool_call_id="c", turn_id="t1")
        assert seen["silent"] is True

        mod.NullPolicy = RecordingPolicy
        ctx2 = _ctx({"loop_guard.enabled": True})
        mod.register(ctx2)
        ctx2.hooks["pre_tool_call"](tool_name="t", args={"a": 1}, session_id="s",
                                    task_id="k", tool_call_id="c", turn_id="t1")
        assert seen["recording"] == 1  # the window is delivered when needed
    finally:
        mod.NullPolicy = real_null


def test_reads_are_detached_and_eviction_incremental():
    """Export/window copies are detached from stored records, and overflow
    eviction removes dedupe state with the evicted events (replay records a
    fresh visible event — Vera finding 2's stale-dedupe repro)."""
    mod = load_plugin_module("lg_detached")
    t = {"abs": 1000.0, "mono": 1000.0}
    ledger = mod.EventLedger(max_events=3, ttl_s=10.0,
                             clock=lambda: t["abs"], monotonic=lambda: t["mono"])
    for i in range(5):
        t["abs"] += 1.0
        t["mono"] += 1.0
        ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": f"c{i}",
                                        "session_id": "s", "task_id": "k",
                                        "turn_id": "t1"},
                      monotonic_now=t["mono"])
    assert ledger.count() == 3
    assert ledger.dropped_overflow == 2
    # c0/c1 were evicted front-first: replaying c0 is a FRESH occurrence.
    t["abs"] += 1.0
    t["mono"] += 1.0
    out = ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c0",
                                          "session_id": "s", "task_id": "k",
                                          "turn_id": "t1"},
                        monotonic_now=t["mono"])
    assert out is not None
    assert ledger.duplicates == 0
    # Detached reads: mutating a returned copy does not touch stored records.
    exported = ledger.export()
    exported[0]["identity"]["session_id"] = "MUTATED"
    assert list(ledger.events())[0]["identity"]["session_id"] == "s"
    window = ledger.window_for(mod.identity_of({"session_id": "s", "task_id": "k"}))
    window[0]["tool"] = "MUTATED"
    assert list(ledger.events())[0]["tool"] == "t"


# --- (2) ownership-safe correlation and cleanup --------------------------------
def test_same_call_id_across_sessions_records_both_pairs():
    """Vera finding 2 repro: two sessions using the same provider call id —
    only the first session's pair was recorded before; the other counted as
    duplicates. Owner-scoped occurrence identity now records both."""
    mod = load_plugin_module("lg_cross_session")
    ledger = mod.EventLedger()
    base = {"tool_name": "t", "tool_call_id": "shared", "task_id": "k",
            "turn_id": "t1"}
    e1 = ledger.record("pre_tool_call", {**base, "session_id": "s1"})
    e2 = ledger.record("pre_tool_call", {**base, "session_id": "s2"})
    assert e1 is not None and e2 is not None and e1 is not e2
    assert ledger.count() == 2
    assert ledger.duplicates == 0
    assert e1["pair_id"] != e2["pair_id"]


def test_same_call_id_across_turns_records_both():
    mod = load_plugin_module("lg_cross_turn")
    ledger = mod.EventLedger()
    base = {"tool_name": "t", "tool_call_id": "shared", "session_id": "s",
            "task_id": "k"}
    e1 = ledger.record("pre_tool_call", {**base, "turn_id": "t1"})
    e2 = ledger.record("pre_tool_call", {**base, "turn_id": "t2"})
    assert e1 is not None and e2 is not None
    assert ledger.count() == 2 and ledger.duplicates == 0


def test_turn_scoped_expiry_leaves_later_turns():
    """Vera finding 2 repro: ending an older turn removed the later turn.
    Expiry is now turn-scoped when the core supplies turn_id (it always does).
    """
    mod = load_plugin_module("lg_turn_expiry")
    ledger = mod.EventLedger()
    ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "a",
                                    "session_id": "s", "task_id": "k",
                                    "turn_id": "1"})
    ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "b",
                                    "session_id": "s", "task_id": "k",
                                    "turn_id": "2"})
    expired = ledger.end_session(session_id="s", task_id="k", turn_id="1")
    assert expired == 1
    remaining = list(ledger.events())
    assert len(remaining) == 1
    assert remaining[0]["identity"]["turn_id"] == "2"


def test_task_only_finalization_abstains():
    """Vera finding 2 repro: task-only finalization cleared BOTH synthetic
    sessions sharing that task. A finalizer is not proof of session
    retirement: without session_id, expiry abstains and is counted."""
    mod = load_plugin_module("lg_task_only")
    ledger = mod.EventLedger()
    ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "a",
                                    "session_id": "s1", "task_id": "k"})
    ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "b",
                                    "session_id": "s2", "task_id": "k"})
    expired = ledger.end_session(task_id="k")
    assert expired == 0
    assert ledger.finalizations_unscoped == 1
    assert ledger.count() == 2


def test_hook_session_end_is_turn_scoped():
    mod = load_plugin_module("lg_hook_turn")
    ctx = _ctx({"loop_guard.enabled": True})
    mod.register(ctx)
    ctx.hooks["pre_tool_call"](tool_name="t", session_id="s", task_id="k",
                               turn_id="1", tool_call_id="a")
    ctx.hooks["pre_tool_call"](tool_name="t", session_id="s", task_id="k",
                               turn_id="2", tool_call_id="b")
    ctx.hooks["on_session_end"](session_id="s", task_id="k", turn_id="1")
    evs = list(ctx.loop_guard_ledger.events())
    assert len(evs) == 1
    assert evs[0]["identity"]["turn_id"] == "2"


def test_replayed_expired_call_id_records_fresh_event():
    """Vera finding 2 repro: replaying a previously expired ID produced no
    visible event because the dedupe entry survived. Dedupe state now expires
    together with the events."""
    mod = load_plugin_module("lg_replay_expired")
    ledger = mod.EventLedger()
    ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c1",
                                    "session_id": "s", "task_id": "k",
                                    "turn_id": "t1"})
    ledger.end_session(session_id="s", task_id="k", turn_id="t1")
    out = ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c1",
                                          "session_id": "s", "task_id": "k",
                                          "turn_id": "t1"})
    assert out is not None
    assert ledger.duplicates == 0
    assert ledger.count() == 1


# --- (3) native replay runtime equivalence --------------------------------------
def test_compaction_boundary_does_not_reset_controller(monkeypatch):
    """Vera finding 3 repro: the installed agent resets at TURN ENTRY, not at
    compaction. Five exact failures + same-turn compaction + a sixth call:
    the old replay invented a reset and allowed; it must now steer too."""
    monkeypatch.setattr(bl, "_native_controller_class",
                        lambda src: (_FakeController, _FakeConfig))
    ident = _ident()
    events = [_call(i + 1, ident) for i in range(5)]
    events.append({"seq": 6, "kind": "boundary", "tool": "-",
                   "target_alias": "compaction", "args_variant": 0,
                   "result_category": "ok", "identity": ident})
    events.append(_call(7, ident))
    r = bl.run_native_guardrails(events, hermes_src="/nonexistent")
    decisions = [e["decision"] for e in r.per_event]
    # _FakeController vetoes from the 5th call of its life; NO reset happened
    # at the compaction boundary, so the 6th and 7th calls stay vetoed.
    assert decisions[:5] == ["allow", "allow", "allow", "allow", "steer"]
    assert decisions[5] == "boundary"
    assert decisions[6] == "steer"
    assert r.first_trigger_seq == 5


def test_run_boundary_starts_fresh_controller(monkeypatch):
    monkeypatch.setattr(bl, "_native_controller_class",
                        lambda src: (_FakeController, _FakeConfig))
    ident = _ident()
    events = [_call(i + 1, ident) for i in range(4)]
    events.append({"seq": 5, "kind": "boundary", "tool": "-",
                   "target_alias": "run", "args_variant": 0,
                   "result_category": "ok", "identity": ident})
    events.append(_call(6, ident))
    r = bl.run_native_guardrails(events, hermes_src="/nonexistent")
    decisions = [e["decision"] for e in r.per_event]
    # A new run is a new agent (agent_init constructs one controller per agent
    # session): the fresh controller restarts the veto sequence at call 5 of
    # the NEW life, so the single post-boundary call is allowed.
    assert decisions == ["allow", "allow", "allow", "allow", "new_run", "allow"]


def test_missing_identity_events_abstain(monkeypatch):
    """Vera finding 3 repro: six events with missing identity collapsed into
    one controller and triggered at event 6. Unprovable placement abstains."""
    monkeypatch.setattr(bl, "_native_controller_class",
                        lambda src: (_FakeController, _FakeConfig))
    events = [_call(i + 1, ident={}) for i in range(6)]
    r = bl.run_native_guardrails(events, hermes_src="/nonexistent")
    assert all(e["decision"] == "abstain" for e in r.per_event)
    assert not r.triggered
    assert r.first_trigger_seq is None


def test_declared_source_attestation(tmp_path, monkeypatch):
    """An already-imported native module reused for a NONEXISTENT re-pin path
    must fail loudly, not silently evaluate against the cached tree."""
    monkeypatch.delenv("HERMES_SRC", raising=False)
    with pytest.raises(RuntimeError, match="not a directory"):
        bl._native_controller_class(str(tmp_path / "missing"))
    empty = tmp_path / "empty-src"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="declared source"):
        bl._native_controller_class(str(empty))
    with pytest.raises(RuntimeError, match="--hermes-src"):
        bl._native_controller_class("")


def test_explicit_empty_mapping_evaluates_nothing():
    """Explicit empty input/label mappings silently evaluated the 11 tracked
    episodes before; an explicit mapping is now honored as given."""
    with NetworkGuard():
        results = bl.run_all({"fixture_id": "empty", "schema": "x",
                              "episodes": []}, {"episodes": {}})
    assert results["episodes"] == 0
    assert results["results"] == []
    assert results["metrics"]["by_baseline"] == {}


def test_coverage_and_schema_validation():
    good = {"fixture_id": "f", "schema": "x", "episodes": [
        {"episode_id": "e1", "split": "calibration", "events": [
            {"seq": 1, "kind": "tool_call", "tool": "t", "target_alias": "x",
             "args_variant": 0, "result_category": "ok", "identity": _ident(),
             "observed": True}]}]}
    validate_inputs(good, {"episodes": {"e1": {"label": "loop",
                                               "split": "calibration"}}})
    # Missing label coverage -> loud error, never implied success.
    with pytest.raises(ValueError, match="coverage"):
        validate_inputs(good, {"episodes": {}})
    # Oracle field in inputs -> error.
    leaked = json.loads(json.dumps(good))
    leaked["episodes"][0]["events"][0]["label"] = "loop"
    with pytest.raises(ValueError, match="oracle"):
        validate_inputs(leaked, {"episodes": {"e1": {"label": "loop",
                                                    "split": "calibration"}}})
    # Unknown label -> error.
    with pytest.raises(ValueError, match="label"):
        validate_inputs(good, {"episodes": {"e1": {"label": "weird",
                                                  "split": "calibration"}}})


def test_error_denominator_reported_separately(monkeypatch):
    """Runner exceptions were removed from the failing baseline's metrics
    bucket; error denominators are now reported against the origin baseline
    and are neither misses nor clean proof."""
    fixture, expected = load_fixture(), load_expected()
    subset = {"fixture_id": "tmp", "schema": "x",
              "episodes": fixture["episodes"][:2]}
    keys = {"episodes": {e["episode_id"]: expected["episodes"][e["episode_id"]]
                         for e in subset["episodes"]}}
    monkeypatch.setattr(bl, "run_exact_signature",
                        lambda events: (_ for _ in ()).throw(RuntimeError("boom3")))
    with NetworkGuard():
        results = bl.run_all(subset, keys, hermes_src=None)
    bucket = results["metrics"]["by_baseline"]["exact_signature"]
    assert bucket["errors"] == 2
    assert bucket["episodes"] == 2
    assert bucket["missed_loops"] == 0  # errors are not counted as misses
    assert any(e["baseline"] == "exact_signature" for e in results["errors"])


def test_hybrid_submits_prefix_only_at_trigger(monkeypatch):
    """Forced trigger at seq 1 submitted later events through completion
    (seq 3) before; only the prefix up to the trigger is submitted now."""
    provider = FakeProvider({"meaningful_progress": {"value": 0.1,
                                                     "confidence": 0.9}})
    events = [{"seq": i + 1, "kind": "liveness", "tool": "-",
               "target_alias": "hb", "args_variant": 0,
               "result_category": "ok", "identity": _ident()}
              for i in range(3)]
    fired = bl.BaselineResult("gate", "", "", True, 1, "steer")
    monkeypatch.setattr(bl, "run_candidate_deterministic", lambda evs: fired)
    r = bl.run_hybrid(events, provider)
    assert r.provider_calls == 1
    window = provider.calls[0].window
    assert len(window) == 1
    assert window[0]["seq"] == 1


def _simulate_runtime(events, hermes_src, reset_at_compaction=False):
    """Independent runtime-ordered simulation: per-key controllers, reset at
    turn entry only, after_call skipped on veto, using the installed classes
    directly (not the replay code path). ``reset_at_compaction`` reproduces
    the OLD invented behavior for comparison."""
    controller_cls, config_cls = bl._native_controller_class(hermes_src)
    eff = bl._effective_native_config(config_cls)
    controllers, last_turn = {}, {}
    decisions = []
    for ev in events:
        if ev.get("kind") == "boundary":
            key = bl._identity_key(ev)
            if ev.get("target_alias") == "run" and key in controllers:
                controllers.pop(key, None)
                last_turn.pop(key, None)
                decisions.append("new_run")
            else:
                if reset_at_compaction and key in controllers:
                    controllers[key].reset_for_turn()
                decisions.append("boundary")
            continue
        if ev.get("kind") not in ("tool_call", "board_call"):
            decisions.append("skip")
            continue
        if not bl._identity_complete(ev):
            decisions.append("abstain")
            continue
        key = bl._identity_key(ev)
        turn = ev["identity"].get("turn")
        ctrl = controllers.get(key)
        if ctrl is None:
            ctrl = controllers[key] = controller_cls(eff)
            last_turn[key] = turn
        elif last_turn[key] != turn:
            ctrl.reset_for_turn()
            last_turn[key] = turn
        args = {"target": ev.get("target_alias"),
                "variant": ev.get("args_variant", 0)}
        pre = ctrl.before_call(ev.get("tool", ""), args)
        if not pre.allows_execution:
            decisions.append(pre.action)
            continue
        if ev.get("result_category") not in bl._KNOWN_OUTCOMES:
            # Uncertain outcome: after_call skipped (no fabricated success).
            decisions.append(pre.action)
            continue
        result = bl.RESULT_STR.get(ev.get("result_category", "unknown"), "{}")
        post = ctrl.after_call(ev.get("tool", ""), args, result,
                               failed=ev.get("result_category")
                               in bl._FAILURE_CATEGORIES)
        decisions.append(bl._max_severity(pre.action, post.action))
    return decisions


def test_real_controller_equivalence_full_corpora(hermes_src):
    """Replay decisions equal the runtime-ordered simulation over EVERY tracked
    episode (v2 + v3) — the native-comparable boundary guarantee."""
    v3 = json.loads((REPO_ROOT / "fixtures" / "v3" / "events.json").read_text())
    episodes = load_fixture()["episodes"] + v3["episodes"]
    with NetworkGuard():
        for ep in episodes:
            replay = bl.run_native_guardrails(ep["events"], hermes_src=hermes_src)
            assert [e["decision"] for e in replay.per_event] == \
                _simulate_runtime(ep["events"], hermes_src), ep["episode_id"]


def test_real_controller_compaction_equivalence(hermes_src):
    """Vera's exact repro against the REAL installed controller: five exact
    failures + same-turn compaction + a sixth call. The runtime-true replay
    keeps escalating (steer); the OLD invented reset at compaction would have
    allowed. Replay must equal the runtime-true simulation, and the two must
    genuinely differ (the boundary case is load-bearing)."""
    ident = _ident()
    events = [_call(i + 1, ident, tool="terminal", target_alias="build",
                    result_category="error") for i in range(5)]
    events.append({"seq": 6, "kind": "boundary", "tool": "-",
                   "target_alias": "compaction", "args_variant": 0,
                   "result_category": "ok", "identity": ident})
    events.append(_call(7, ident, tool="terminal", target_alias="build",
                        result_category="error"))
    with NetworkGuard():
        replay = bl.run_native_guardrails(events, hermes_src=hermes_src)
        runtime_true = _simulate_runtime(events, hermes_src)
        invented_reset = _simulate_runtime(events, hermes_src,
                                            reset_at_compaction=True)
    replay_decisions = [e["decision"] for e in replay.per_event]
    assert replay_decisions == runtime_true
    assert replay_decisions != invented_reset  # compaction matters here
    assert replay_decisions[-1] == "steer"     # exact_failure_block_after=5
    assert invented_reset[-1] == "allow"       # the old fabricated reset
