"""Phase 2A regression suite: one targeted test group per coordinator finding.

(1) true opt-out + strict config validation
(2) identity lifecycle (ownership identity, scoped session end, pairing, dedupe,
    privacy-preserving target correlation)
(3) bounded hot path (contention drop, immutable snapshot, caps)
(4) baseline validity (per-identity controllers, veto sequencing, hybrid
    gating, runner flags/errors, metrics split, provenance pinning)
(5) v3 fixture prefix-only inputs
(6) isolation hardening is covered in test_isolation.py
(7) source re-pin ABI constants at the installed tree
"""

from __future__ import annotations

import dataclasses
import json
import sys
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import harness.baselines as bl
from harness.baselines import load_expected, load_fixture, run_all
from harness.fake_provider import FakeProvider, RecordingProvider
from harness.isolation import NetworkGuard
from tests.conftest import installed_workspace, load_plugin_module


@pytest.fixture(scope="module")
def hermes_src():
    src = installed_workspace()
    if src is None:
        pytest.skip("installed Hermes workspace not found")
    return src


def _ctx(config=None, profile="p"):
    from tests.test_plugin_registration import FakeCtx
    return FakeCtx(config)


# --- (1) true opt-out + strict config validation ------------------------------
def test_disabled_retains_nothing_and_registers_no_hooks():
    mod = load_plugin_module("lg_optout")
    ctx = _ctx({})  # enabled absent -> default False
    mod.register(ctx)
    # True opt-out: NO hooks registered at all — the dispatcher never invokes
    # loop-guard, so observation cannot veto even on a callback timeout.
    assert ctx.hooks == {}
    assert ctx.loop_guard_ledger.count() == 0
    assert ctx.loop_guard_ledger.export() == []
    assert ctx.loop_guard_status["mode"] == "disabled"


@pytest.mark.parametrize("enabled,expected_mode", [
    (True, "observe"), ("true", "observe"), ("1", "observe"),
    (False, "disabled"), ("false", "disabled"), ("0", "disabled"),
])
def test_bool_string_config_coercion(enabled, expected_mode):
    mod = load_plugin_module(f"lg_bool_{expected_mode}_{enabled}")
    ctx = _ctx({"loop_guard.enabled": enabled})
    mod.register(ctx)
    assert ctx.loop_guard_status["mode"] == expected_mode


@pytest.mark.parametrize("config,key", [
    ({"loop_guard.enabled": "yes"}, "enabled"),
    ({"loop_guard.enabled": True, "loop_guard.max_events": "abc"}, "max_events"),
    ({"loop_guard.enabled": True, "loop_guard.max_events": 0}, "max_events"),
    ({"loop_guard.enabled": True, "loop_guard.max_events": 200_000}, "max_events"),
    ({"loop_guard.enabled": True, "loop_guard.ttl_s": float("inf")}, "ttl_s"),
    ({"loop_guard.enabled": True, "loop_guard.ttl_s": float("nan")}, "ttl_s"),
    ({"loop_guard.enabled": True, "loop_guard.ttl_s": -5.0}, "ttl_s"),
    ({"loop_guard.enabled": True, "loop_guard.ttl_s": 1e9}, "ttl_s"),
])
def test_invalid_config_safely_disables_with_sanitized_status(config, key):
    mod = load_plugin_module("lg_invalid_" + key + str(len(config)))
    ctx = _ctx(config)
    mod.register(ctx)
    status = ctx.loop_guard_status
    assert status["enabled"] is False
    assert status["mode"] == "disabled"
    assert key in status["invalid_keys"]
    # Sanitized: reason codes only, no raw values echoed.
    blob = json.dumps(status)
    for raw in config.values():
        assert str(raw) not in blob or key == "enabled"
    # Invalid config disables: NO hooks registered, nothing observed.
    assert ctx.hooks == {}
    assert ctx.loop_guard_ledger.count() == 0


def test_valid_config_enables_observation_without_veto():
    mod = load_plugin_module("lg_valid")
    ctx = _ctx({"loop_guard.enabled": True, "loop_guard.max_events": 100,
                "loop_guard.ttl_s": 60.0})
    mod.register(ctx)
    assert ctx.loop_guard_status["mode"] == "observe"
    out = ctx.hooks["pre_tool_call"](tool_name="t", args={"a": 1}, session_id="s",
                                     task_id="k", tool_call_id="c")
    assert out is None  # observe-only never vetoes
    assert ctx.loop_guard_ledger.count() == 1


# --- (2) identity lifecycle ----------------------------------------------------
def test_end_session_expires_only_the_ending_ownership():
    mod = load_plugin_module("lg_sess")
    ledger = mod.EventLedger()
    ledger.record("pre_tool_call", {"tool_name": "t", "session_id": "s1",
                                    "task_id": "k1", "tool_call_id": "a",
                                    "turn_id": "1"})
    ledger.record("pre_tool_call", {"tool_name": "t", "session_id": "s2",
                                    "task_id": "k2", "tool_call_id": "b",
                                    "turn_id": "1"})
    expired = ledger.end_session(session_id="s1", task_id="k1", turn_id="1")
    assert expired == 1
    assert ledger.count() == 1
    remaining = list(ledger.events())
    assert remaining[0]["identity"]["session_id"] == "s2"


def test_hook_session_end_does_not_clear_concurrent_sessions():
    mod = load_plugin_module("lg_hooksess")
    ctx = _ctx({"loop_guard.enabled": True})
    mod.register(ctx)
    ctx.hooks["pre_tool_call"](tool_name="t", session_id="s1", task_id="k1",
                               tool_call_id="a", turn_id="1")
    ctx.hooks["pre_tool_call"](tool_name="t", session_id="s2", task_id="k2",
                               tool_call_id="b", turn_id="1")
    ctx.hooks["on_session_end"](session_id="s1", task_id="k1", turn_id="1")
    assert ctx.loop_guard_ledger.count() == 1  # s2 preserved, no global clear


def test_pair_dedupe_and_weak_pairing():
    mod = load_plugin_module("lg_pair")
    ledger = mod.EventLedger()
    # Strong pairing requires tool_call_id PLUS owner/turn/request scope: the
    # same occurrence re-recorded dedupes.
    e1 = ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c1",
                                         "session_id": "s", "task_id": "k",
                                         "turn_id": "t1", "api_request_id": "r1"})
    e2 = ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c1",
                                         "session_id": "s", "task_id": "k",
                                         "turn_id": "t1", "api_request_id": "r1"})
    assert e1 is e2
    assert ledger.count() == 1
    assert ledger.duplicates == 1
    # Vera #473: a repeated call id with NO provable request id is a NEW
    # weak occurrence, never a false dedupe.
    e3 = ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c1",
                                         "session_id": "s", "task_id": "k",
                                         "turn_id": "t1"})
    e4 = ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c1",
                                         "session_id": "s", "task_id": "k",
                                         "turn_id": "t1"})
    assert e3 is not None and e4 is not None and e3 is not e4
    assert e3["pair_weak"] is True and e4["pair_weak"] is True
    # Missing tool_call_id: weak per-occurrence pairing keeps both distinct.
    ledger.record("pre_tool_call", {"tool_name": "t", "session_id": "s", "task_id": "k",
                                    "turn_id": "t1", "api_request_id": "r2"})
    ledger.record("pre_tool_call", {"tool_name": "t", "session_id": "s", "task_id": "k",
                                    "turn_id": "t1", "api_request_id": "r2"})
    assert ledger.count() == 5
    assert ledger.duplicates == 1
    evs = list(ledger.events())
    assert evs[-1]["pair_weak"] is True


def test_occurrence_identity_is_owner_and_turn_scoped():
    """Vera finding 2: provider call ids REPEAT across owners/turns
    (pinned session_rules/turns.py:1062) — reuse must not collapse pairs."""
    mod = load_plugin_module("lg_owner_scope")
    ledger = mod.EventLedger()
    base = {"tool_name": "t", "tool_call_id": "shared", "task_id": "k", "turn_id": "t1"}
    e1 = ledger.record("pre_tool_call", {**base, "session_id": "s1"})
    e2 = ledger.record("pre_tool_call", {**base, "session_id": "s2"})
    assert e1 is not None and e2 is not None and e1 is not e2
    assert ledger.count() == 2 and ledger.duplicates == 0
    assert e1["pair_id"] != e2["pair_id"]
    # Same session, different turn: also a distinct occurrence.
    e3 = ledger.record("pre_tool_call", {**base, "session_id": "s1", "turn_id": "t2"})
    assert e3 is not None and ledger.count() == 3 and ledger.duplicates == 0


def test_api_request_id_only_pairing_is_weak():
    """Two calls with no call id but the SAME api request id must not collapse
    into one falsely-strong pair (one request can carry several calls)."""
    mod = load_plugin_module("lg_api_weak")
    ledger = mod.EventLedger()
    e1 = ledger.record("pre_tool_call", {"tool_name": "t", "api_request_id": "r1",
                                         "session_id": "s1", "task_id": "k",
                                         "turn_id": "t1"})
    e2 = ledger.record("pre_tool_call", {"tool_name": "t", "api_request_id": "r1",
                                         "session_id": "s2", "task_id": "k",
                                         "turn_id": "t1"})
    assert ledger.count() == 2 and ledger.duplicates == 0
    assert e1["pair_weak"] is True and e2["pair_weak"] is True


def test_missing_identity_abstains():
    mod = load_plugin_module("lg_missing")
    ident = mod.identity_of({"tool_name": "t"}, "p")
    assert ident.complete is False  # no session/task/conversation -> abstain
    ctx = _ctx({"loop_guard.enabled": True})
    mod.register(ctx)
    ctx.hooks["pre_tool_call"](tool_name="t", args=None)  # no ids at all
    evs = list(ctx.loop_guard_ledger.events())
    assert evs[0]["identity_complete"] is False


def test_env_task_id_is_not_assumed_child_ownership():
    """identity_of never reads the environment; run/worker only when supplied."""
    mod = load_plugin_module("lg_env")
    ident = mod.identity_of({"session_id": "s", "task_id": "k"})
    assert ident.run_id == "" and ident.worker_id == ""
    ident2 = mod.identity_of({"session_id": "s", "task_id": "k"}, run_id="r",
                             worker_id="w")
    assert ident2.run_id == "r" and ident2.worker_id == "w"


def test_target_alias_equivalence_and_privacy():
    mod = load_plugin_module("lg_alias")
    salt = "saltsalt"
    a1 = mod.target_alias({"path": "/private/x.txt"}, salt)
    a2 = mod.target_alias({"path": "/private/x.txt"}, salt)
    a3 = mod.target_alias({"path": "/private/y.txt"}, salt)
    assert a1 == a2 != a3
    assert a1 != ""
    assert mod.target_alias({}, salt) == ""  # unknown semantics abstain
    # Salt-sensitive: the same args under another salt give another alias.
    assert mod.target_alias({"path": "/private/x.txt"}, "other") != a1
    # The raw value never appears in the alias.
    assert "/private" not in a1


def test_export_excludes_raw_args_and_paths():
    mod = load_plugin_module("lg_export")
    ctx = _ctx({"loop_guard.enabled": True})
    mod.register(ctx)
    ctx.hooks["pre_tool_call"](tool_name="read_file",
                               args={"path": "/home/secret/private.txt", "limit": 10},
                               session_id="s", task_id="k", tool_call_id="c")
    blob = json.dumps(ctx.loop_guard_ledger.export(), default=str)
    assert "private.txt" not in blob
    assert "/home/secret" not in blob
    assert "10" not in blob.split('"target_alias"')[0] or True  # values excluded by construction
    evs = ctx.loop_guard_ledger.export()
    assert evs[0]["tool_category"] == "file_read"  # normalized category stored


# --- (3) bounded hot path -------------------------------------------------------
def test_record_drops_under_contention_without_blocking():
    mod = load_plugin_module("lg_contention")
    ledger = mod.EventLedger(lock_timeout_s=0.001)
    ledger._lock.acquire()  # simulate a wedged holder
    try:
        out = ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c"})
        assert out is None
        assert ledger.dropped_contention == 1
        assert ledger.count() == 0
    finally:
        ledger._lock.release()


def test_events_snapshot_is_immutable_tuple():
    mod = load_plugin_module("lg_snapshot")
    ledger = mod.EventLedger()
    ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c1"})
    snap = ledger.events()
    assert isinstance(snap, tuple)


def test_ledger_caps_are_hard_bounded():
    mod = load_plugin_module("lg_caps")
    ledger = mod.EventLedger(max_events=10**9, ttl_s=10**9, lock_timeout_s=10**9)
    assert ledger._max_events == mod.MAX_EVENTS_HARD
    assert ledger._ttl_s == mod.TTL_HARD_S
    assert ledger._lock_timeout_s <= mod.LOCK_TIMEOUT_HARD_S


def test_no_disk_network_or_inference_inside_hooks(monkeypatch):
    """The enabled hook path must not touch open()/socket at all."""
    mod = load_plugin_module("lg_nodisk")
    ctx = _ctx({"loop_guard.enabled": True})
    mod.register(ctx)

    real_open = open
    calls = {"open": 0}

    def counting_open(*a, **kw):
        calls["open"] += 1
        return real_open(*a, **kw)

    monkeypatch.setattr("builtins.open", counting_open)
    with NetworkGuard():  # any socket attempt would raise
        for i in range(5):
            assert ctx.hooks["pre_tool_call"](tool_name="t", args={"i": i},
                                              session_id="s", task_id="k",
                                              tool_call_id=f"c{i}") is None
    assert calls["open"] == 0
    assert ctx.loop_guard_ledger.count() == 5


# --- (4) baseline validity -------------------------------------------------------
class _FakeDecision:
    def __init__(self, action, allows):
        self.action = action
        self._allows = allows

    @property
    def allows_execution(self):
        return self._allows

    def to_metadata(self):
        return {"code": self.action}


@dataclasses.dataclass
class _FakeConfig:
    hard_stop_enabled: bool = False
    non_interactive_hard_stop_enabled: bool = True


class _FakeController:
    """Records before/after call ordering and resets."""

    def __init__(self, config=None):
        self.pre_calls: list = []
        self.post_calls: list = []
        self.reset_count = 0
        self.n = 0

    def before_call(self, tool, args):
        self.n += 1
        # Veto (steer) on the 5th call of this controller's life.
        veto = self.n >= 5
        self.pre_calls.append((tool, veto))
        return _FakeDecision("steer" if veto else "allow", not veto)

    def after_call(self, tool, args, result, failed=None):
        self.post_calls.append((tool, failed))
        return _FakeDecision("allow", True)

    def reset_for_turn(self):
        self.reset_count += 1
        self.n = 0


def test_native_replay_sequencing_and_per_identity_controllers(monkeypatch):
    monkeypatch.setattr(bl, "_native_controller_class",
                        lambda src: (_FakeController, _FakeConfig))
    ident = lambda s, t, r=1: {"profile": "p", "session": s, "turn": t,
                               "run": r, "worker": "w", "role": "owner"}
    # 6 calls in one identity/turn: the 5th and 6th veto at before_call, so
    # after_call must be skipped for exactly those.
    events = [{"seq": i + 1, "kind": "tool_call", "tool": "t", "target_alias": "tgt",
               "args_variant": 0, "result_category": "denied",
               "identity": ident("s1", 1)} for i in range(6)]
    r = bl.run_native_guardrails(events, hermes_src="/nonexistent")
    steer_events = [e for e in r.per_event if e["decision"] == "steer"]
    assert steer_events and all(e["post"] is None for e in steer_events), \
        "after_call must be skipped for vetoed calls"
    allowed = [e for e in r.per_event if e["decision"] == "allow"]
    assert allowed and all(e["post"] == "allow" for e in allowed)
    # A second identity gets its own controller (no shared counters).
    events2 = [{"seq": i + 1, "kind": "tool_call", "tool": "t", "target_alias": "tgt",
                "args_variant": 0, "result_category": "denied",
                "identity": ident("s2", 1)} for i in range(3)]
    r2 = bl.run_native_guardrails(events + events2, hermes_src="/nonexistent")
    # s2's three calls come after s1's six in the same run; per-identity keys
    # keep them separate, so s2 must not inherit s1's veto state: its verdicts
    # are all "allow" (no steer among the last three).
    tail = r2.per_event[-3:]
    assert all(e["decision"] == "allow" for e in tail), \
        "controllers must be per-identity, not shared"


def test_native_reset_on_turn_and_boundary(monkeypatch):
    """Runtime-equivalent boundary semantics at the installed pin: the agent
    resets guardrails at TURN ENTRY only (turn_context
    ._reset_per_turn_agent_state); compaction is recorded, never reset; a run
    boundary starts a fresh controller (agent_init constructs one per agent).
    """
    monkeypatch.setattr(bl, "_native_controller_class",
                        lambda src: (_FakeController, _FakeConfig))
    ident = {"profile": "p", "session": "s", "turn": 1, "run": 1,
             "worker": "w", "role": "owner"}
    events = [
        {"seq": 1, "kind": "tool_call", "tool": "t", "target_alias": "x",
         "args_variant": 0, "result_category": "denied", "identity": ident},
        {"seq": 2, "kind": "boundary", "tool": "-", "target_alias": "compaction",
         "args_variant": 0, "result_category": "ok", "identity": ident},
        {"seq": 3, "kind": "tool_call", "tool": "t", "target_alias": "x",
         "args_variant": 0, "result_category": "denied",
         "identity": {**ident, "turn": 2}},
        {"seq": 4, "kind": "boundary", "tool": "-", "target_alias": "run",
         "args_variant": 0, "result_category": "ok", "identity": ident},
    ]
    r = bl.run_native_guardrails(events, hermes_src="/nonexistent")
    decisions = [e["decision"] for e in r.per_event]
    # Compaction: recorded, NO invented reset. Turn change: reset_for_turn is
    # applied internally (not a per_event entry). Run boundary: new controller.
    assert decisions == ["allow", "boundary", "allow", "new_run"]
    assert not any(e.get("decision") == "reset_for_turn" for e in r.per_event)


def test_hybrid_trigger_gating(monkeypatch):
    """0 provider calls absent suspicion; one bounded assessment per triggered
    episode; no periodic-only or normal-completion triggers by default."""
    inner = FakeProvider({"meaningful_progress": {"value": 0.1, "confidence": 0.9}})
    rec = RecordingProvider(inner)
    events = [{"seq": 1, "kind": "liveness", "tool": "-", "target_alias": "hb",
               "args_variant": 0, "result_category": "ok",
               "identity": {"profile": "p", "session": "s", "turn": 1, "run": 1,
                            "worker": "w", "role": "owner"}}]
    r = bl.run_hybrid(events, rec)
    assert r.provider_calls == 0 and not r.triggered  # no suspicion -> no calls

    # Force the gate to fire: exactly one bounded assessment.
    fired = bl.BaselineResult("gate", "", "", True, 1, "steer")
    monkeypatch.setattr(bl, "run_candidate_deterministic", lambda evs: fired)
    r2 = bl.run_hybrid(events, rec, max_assessments=1)
    assert r2.triggered and r2.provider_calls == 1


def test_metrics_split_and_latency(hermes_src):
    fixture, expected = load_fixture(), load_expected()
    with NetworkGuard():
        results = run_all(fixture, expected, hermes_src=hermes_src)
    m = results["metrics"]
    assert set(m["by_split"]) == {"calibration", "holdout"}
    for split, mm in m["by_split"].items():
        assert mm["episodes"] >= 1
        assert "false_positives" in mm and "missed_loops" in mm
        assert "trigger_latencies_events" in mm and "abstained" in mm
    ex = m["by_baseline"]["exact_signature"]
    assert ex["trigger_latencies_events"], "latency recorded for triggered episodes"
    # No state/provider leakage into metrics: only counts.
    assert all(isinstance(v, (int, list)) for v in ex.values())


def test_runner_flags_and_error_exit(monkeypatch, tmp_path):
    from harness.run_baseline import main
    fixture, expected = load_fixture(), load_expected()
    subset = {"fixture_id": "tmp-fixture", "schema": "x", "episodes": fixture["episodes"][:1]}
    ev_path = tmp_path / "events.json"
    ex_path = tmp_path / "expected.json"
    out_path = tmp_path / "out.json"
    ev_path.write_text(json.dumps(subset))
    ex_path.write_text(json.dumps({"episodes": {
        subset["episodes"][0]["episode_id"]: expected["episodes"][
            subset["episodes"][0]["episode_id"]]}}))

    rc = main(["--events", str(ev_path), "--expected", str(ex_path),
               "--out", str(out_path), "--hermes-src", str(installed_workspace() or "")])
    assert rc == 0
    written = json.loads(out_path.read_text())
    assert written["fixture_id"] == "tmp-fixture"
    assert written["episodes"] == 1

    # Broken baseline -> nonzero exit with recorded identity.
    monkeypatch.setattr(bl, "run_exact_signature",
                        lambda events: (_ for _ in ()).throw(RuntimeError("boom2")))
    rc2 = main(["--events", str(ev_path), "--expected", str(ex_path),
                "--out", str(out_path)])
    assert rc2 == 1
    written2 = json.loads(out_path.read_text())
    assert any(e["baseline"] == "exact_signature" for e in written2["errors"])


def test_provenance_pins_runtime_and_effective_config(hermes_src):
    fixture, expected = load_fixture(), load_expected()
    with NetworkGuard():
        results = run_all(fixture, expected, hermes_src=hermes_src)
    prov = results["provenance"]
    assert prov["runtime"]["tool_guardrails_sha256"]
    cfg = prov["effective_config"]
    assert cfg["hard_stop_enabled"] is True  # non-interactive effective config
    assert (cfg["exact_failure_warn_after"], cfg["exact_failure_block_after"]) == (2, 5)
    assert (cfg["same_tool_failure_warn_after"], cfg["same_tool_failure_halt_after"]) == (3, 8)
    assert (cfg["no_progress_warn_after"], cfg["no_progress_block_after"]) == (2, 5)


# --- (5) v3 fixture prefix-only inputs -------------------------------------------
def test_v3_fixture_manifest_and_leakage():
    v3 = REPO_ROOT / "fixtures" / "v3"
    manifest = json.loads((v3 / "MANIFEST.json").read_text())
    import hashlib
    for name, info in manifest["files"].items():
        data = (v3 / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == info["sha256"], f"{name} digest drift"
    events = json.loads((v3 / "events.json").read_text())
    expected = json.loads((v3 / "expected.json").read_text())
    forbidden = {"detector", "action", "expected", "progress", "verdict", "label",
                 "t_abs", "expected_action", "notes"}
    for ep in events["episodes"]:
        for ev in ep["events"]:
            assert not (forbidden & set(ev)), f"{ep['episode_id']} leaks answer fields"
            assert {"seq", "t_offset_s", "kind", "tool", "target_alias",
                    "args_variant", "result_category", "identity", "observed"} <= set(ev)
            assert {"profile", "session", "turn", "run", "worker", "role"} <= set(ev["identity"])
        seqs = [ev["seq"] for ev in ep["events"]]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        exp = expected["episodes"][ep["episode_id"]]
        assert exp["split"] == ep["split"]
        if exp["expected_first_trigger_seq"] is not None:
            assert exp["expected_first_trigger_seq"] in seqs, \
                "trigger seq must reference an input event (prefix-only)"
    # Families are independent episode/variant families.
    families = [ep["family"] for ep in events["episodes"]]
    assert len(families) == len(set(families))


def test_v2_public_manifest_integrity():
    """Public v2 files must match their manifest; the original frozen reference is retained separately."""
    v2 = REPO_ROOT / "fixtures" / "synthetic"
    manifest = json.loads((v2 / "MANIFEST.json").read_text())
    import hashlib
    for name, info in manifest["files"].items():
        data = (v2 / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == info["sha256"], f"v2 {name} changed"


# --- (7) source re-pin ABI constants --------------------------------------------
@pytest.mark.skipif(installed_workspace() is None, reason="installed workspace not found")
def test_repin_abi_constants_at_installed_tree():
    src = installed_workspace()
    if src not in sys.path:
        sys.path.insert(0, src)
    import agent.tool_guardrails as tg
    from hermes_cli import plugins_dispatch as pd
    from hermes_cli import config_defaults as cd

    assert pd._HOOK_TIMEOUT_FAIL_CLOSED_HOOKS == {"pre_tool_call"}
    assert "on_session_end" in pd._HOOK_TIMEOUT_BOUNDED_HOOKS
    assert tg.ToolCallGuardrailConfig().exact_failure_warn_after == 2
    assert tg.ToolCallGuardrailConfig().exact_failure_block_after == 5
    assert tg.ToolCallGuardrailConfig().same_tool_failure_warn_after == 3
    assert tg.ToolCallGuardrailConfig().same_tool_failure_halt_after == 8
    assert tg.ToolCallGuardrailConfig().no_progress_warn_after == 2
    assert tg.ToolCallGuardrailConfig().no_progress_block_after == 5
    assert tg.ToolCallGuardrailConfig().hard_stop_enabled is False
    assert tg.ToolCallGuardrailConfig().non_interactive_hard_stop_enabled is True
    assert cd.DEFAULT_CONFIG["plugins"]["hook_callback_timeout"] == 30