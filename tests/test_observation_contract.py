"""Vera #642 findings 1-4 (+ config): observation-contract regression tests.

One inert synthetic test group per reproduced defect. No real dispatcher, no
network, no model: fake clocks and FakeCtx only. Each test FAILS on baseline
5990114e and passes after the correction.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tests.conftest import load_plugin_module
from tests.test_plugin_registration import FakeCtx

# --- finding 1: retention / expiry / late admission ---------------------------


def test_expired_rows_hidden_on_idle_read():
    """Vera #642-1: a fake clock advanced beyond TTL left an idle row visible.

    Age now has an enforceable read meaning: expired rows are not visible
    until a later admission evicts them.
    """
    mod = load_plugin_module("lgc_idle_ttl")
    t = {"abs": 1000.0, "mono": 1000.0}
    ledger = mod.EventLedger(ttl_s=10.0, clock=lambda: t["abs"],
                             monotonic=lambda: t["mono"])
    ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c1",
                                    "session_id": "s", "task_id": "k",
                                    "turn_id": "t1"}, monotonic_now=t["mono"])
    assert ledger.count() == 1
    t["abs"] += 100.0
    t["mono"] += 100.0
    # No new admission: the expired row must still be invisible.
    assert list(ledger.events()) == []
    assert ledger.count() == 0


def test_expired_occurrence_does_not_win_dedupe():
    """Vera #642-1: dedupe preceded prune, so a repeat of an EXPIRED
    occurrence returned its old timestamp and counted a duplicate."""
    mod = load_plugin_module("lgc_dedupe_ttl")
    t = {"abs": 1000.0, "mono": 1000.0}
    ledger = mod.EventLedger(ttl_s=10.0, clock=lambda: t["abs"],
                             monotonic=lambda: t["mono"])
    payload = {"tool_name": "t", "tool_call_id": "c1", "session_id": "s",
               "task_id": "k", "conversation_id": "conv", "turn_id": "t1",
               "api_request_id": "t1:api:0"}
    first = ledger.record("pre_tool_call", payload, monotonic_now=t["mono"])
    assert first is not None
    t["abs"] += 100.0
    t["mono"] += 100.0
    again = ledger.record("pre_tool_call", payload, monotonic_now=t["mono"])
    assert again is not None
    assert again is not first            # fresh occurrence, not the stale row
    assert again["t_abs"] == t["abs"]    # current timestamp, not the old one
    assert ledger.duplicates == 0
    assert ledger.count() == 1


def test_retired_turn_fences_late_placed_admission():
    """Vera #642-1: finalizing a turn while an abandoned worker was pending
    left zero events; releasing it inserted a row for the finalized turn.
    A placed (strong) late admission is fenced and counted; weak/unplaced
    admissions still record fresh (the #473 replay contract)."""
    mod = load_plugin_module("lgc_fence")
    ledger = mod.EventLedger()
    payload = {"tool_name": "t", "tool_call_id": "c1", "session_id": "s",
               "task_id": "k", "conversation_id": "conv", "turn_id": "t1",
               "api_request_id": "t1:api:0"}
    ledger.record("pre_tool_call", payload)
    expired = ledger.end_session(session_id="s", task_id="k", turn_id="t1")
    assert expired == 1
    late = ledger.record("pre_tool_call", payload)
    assert late is None                  # fenced: retirement is not undone
    assert ledger.dropped_retired == 1
    assert ledger.count() == 0
    # Control: a weak (unplaced) late admission records a fresh event.
    weak = ledger.record("pre_tool_call", {"tool_name": "t",
                                           "tool_call_id": "c2",
                                           "session_id": "s", "task_id": "k",
                                           "turn_id": "t1"})
    assert weak is not None
    assert ledger.duplicates == 0
    assert ledger.count() == 1


# --- finding 2: bounded ingestion / storage -----------------------------------


def test_ttl_eviction_work_is_bounded():
    """Vera #642-2: 100k legal retained events at a shared timestamp made the
    next record() remove 100k list heads under the lock (quadratic pop(0)).
    Per-admission eviction work is now bounded."""
    mod = load_plugin_module("lgc_bounded_evict")
    t = {"abs": 1000.0, "mono": 1000.0}
    ledger = mod.EventLedger(max_events=mod.MAX_EVENTS_HARD, ttl_s=100.0,
                             clock=lambda: t["abs"], monotonic=lambda: t["mono"])
    for i in range(100_000):
        ledger.record("pre_tool_call",
                      {"tool_name": "t", "tool_call_id": f"c{i}",
                       "session_id": "s", "task_id": "k", "turn_id": "t1"},
                      monotonic_now=t["mono"])
    assert ledger.count() == 100_000
    t["abs"] += 500.0
    t["mono"] += 500.0
    t0 = time.monotonic()
    out = ledger.record("pre_tool_call",
                        {"tool_name": "t", "tool_call_id": "fresh",
                         "session_id": "s", "task_id": "k", "turn_id": "t1"},
                        monotonic_now=t["mono"])
    elapsed = time.monotonic() - t0
    assert out is not None
    assert elapsed < 1.0, f"admission eviction work unbounded: {elapsed:.2f}s"
    assert ledger.count() == 1           # expired rows hidden on read
    assert ledger.dropped_expired >= 1


def test_raw_field_sizes_are_bounded():
    """Vera #642-2: the row cap did not cap raw field sizes."""
    mod = load_plugin_module("lgc_field_bound")
    ledger = mod.EventLedger()
    event = ledger.record(
        "pre_tool_call",
        {"tool_name": "T" * 500, "tool_call_id": "C" * 500,
         "session_id": "S" * 500, "task_id": "K" * 500,
         "conversation_id": "V" * 500, "turn_id": "t1",
         "status": "ST" * 250, "error_type": "E" * 500})
    assert event is not None
    bound = mod.FIELD_BOUND_S
    assert len(event["tool"]) <= bound
    assert len(event["tool_call_id"]) <= bound
    assert len(event["identity"]["session_id"]) <= bound
    assert len(event["identity"]["task_id"]) <= bound
    assert len(event["identity"]["conversation_id"]) <= bound
    assert len(event["status"]) <= bound
    assert len(event["error_type"]) <= bound


def test_long_prefix_targets_are_not_silently_equal():
    """Vera #642-2: distinct long targets sharing a 64-char prefix received
    an identical alias; alias equality in that class was not evidence of
    target equivalence."""
    mod = load_plugin_module("lgc_alias_prefix")
    salt = "saltsalt"
    prefix = "P" * 70
    a1, info1 = mod.target_alias_with_info({"path": prefix + "alpha"}, salt)
    a2, info2 = mod.target_alias_with_info({"path": prefix + "bravo"}, salt)
    assert a1 != a2, "distinct long targets collapsed to one alias"
    assert info1["approx"] and info2["approx"]
    # Short distinct targets stay exact and distinct (control).
    s1, si1 = mod.target_alias_with_info({"path": "/private/x.txt"}, salt)
    s2, si2 = mod.target_alias_with_info({"path": "/private/y.txt"}, salt)
    assert s1 != s2 and not si1["approx"] and not si2["approx"]


# --- finding 3: occurrence/stage pairing and snapshots -------------------------


def test_pre_post_share_occurrence_token_and_join():
    """Vera #642-3: pre and post for one fully placed call produced two
    records with two different pair_ids (hook name in the key) and no join
    helper. Occurrence identity is now stage-independent and joinable."""
    mod = load_plugin_module("lgc_occurrence")
    ledger = mod.EventLedger()
    base = {"tool_name": "t", "tool_call_id": "c1", "session_id": "s",
            "task_id": "k", "conversation_id": "conv", "turn_id": "t1",
            "api_request_id": "t1:api:0"}
    pre = ledger.record("pre_tool_call", base)
    post = ledger.record("post_tool_call", {**base, "status": "ok"})
    assert pre is not None and post is not None
    assert pre["occurrence_id"] == post["occurrence_id"]   # one occurrence
    assert pre["pair_id"] != post["pair_id"]               # stage dedupe kept
    assert pre["pair_weak"] is False and post["pair_weak"] is False
    stages = ledger.stages_for(pre["occurrence_id"])
    assert set(stages) == {"pre_tool_call", "post_tool_call"}
    assert stages["post_tool_call"]["status"] == "ok"


def test_missing_and_duplicate_stage_pairing():
    """Vera #642-3: real pre/post success, missing and duplicate-stage
    controls."""
    mod = load_plugin_module("lgc_stage_controls")
    ledger = mod.EventLedger()
    base = {"tool_name": "t", "tool_call_id": "c1", "session_id": "s",
            "task_id": "k", "conversation_id": "conv", "turn_id": "t1",
            "api_request_id": "t1:api:0"}
    # Missing stage: only a pre delivery exists.
    pre = ledger.record("pre_tool_call", base)
    stages = ledger.stages_for(pre["occurrence_id"])
    assert set(stages) == {"pre_tool_call"}
    # Duplicate stage: the same stage re-delivered dedupes to one record.
    post1 = ledger.record("post_tool_call", {**base, "status": "ok"})
    post2 = ledger.record("post_tool_call", {**base, "status": "ok"})
    assert post1 is post2
    assert ledger.duplicates == 1
    stages = ledger.stages_for(pre["occurrence_id"])
    assert set(stages) == {"pre_tool_call", "post_tool_call"}
    # Weak occurrences claim no correlation: distinct per delivery.
    w1 = ledger.record("pre_tool_call", {"tool_name": "t",
                                         "tool_call_id": "c2",
                                         "session_id": "s", "task_id": "k",
                                         "turn_id": "t1"})
    w2 = ledger.record("pre_tool_call", {"tool_name": "t",
                                         "tool_call_id": "c2",
                                         "session_id": "s", "task_id": "k",
                                         "turn_id": "t1"})
    assert w1 is not w2 and w1["pair_weak"] and w2["pair_weak"]


def test_events_view_is_detached():
    """Vera #642-3: events() exposed mutable stored dicts through its tuple;
    changing a returned identity changed the next export."""
    mod = load_plugin_module("lgc_detached_view")
    ledger = mod.EventLedger()
    ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c1",
                                    "session_id": "s", "task_id": "k",
                                    "turn_id": "t1"})
    view = list(ledger.events())
    view[0]["identity"]["session_id"] = "MUTATED"
    view[0]["tool"] = "MUTATED"
    fresh = list(ledger.events())
    assert fresh[0]["identity"]["session_id"] == "s"
    assert fresh[0]["tool"] == "t"


def test_snapshot_invalidation_is_not_lost():
    """Vera #642-3: a deterministic interleaving between snapshot creation
    and dirty-flag clear lost a writer's invalidation (two rows stored, count
    one until the next write)."""
    mod = load_plugin_module("lgc_race")
    t = {"abs": 1000.0, "mono": 1000.0}
    ledger = mod.EventLedger(ttl_s=10.0, clock=lambda: t["abs"],
                             monotonic=lambda: t["mono"])
    ledger.record("pre_tool_call", {"tool_name": "t", "tool_call_id": "c1",
                                    "session_id": "s", "task_id": "k",
                                    "turn_id": "t1"}, monotonic_now=t["mono"])
    ledger.count()  # publish a clean snapshot first
    late = {"t_abs": t["abs"], "t_mono": t["mono"], "pair_id": "late",
            "hook": "pre_tool_call", "identity": {"session_id": "s",
                                                  "task_id": "k", "turn_id": "t1"},
            "ownership": ("", "s", "k", "")}

    class RacyList(list):
        """Appends the writer's row AFTER the reader materialises the
        snapshot content but BEFORE the reader clears the dirty flag."""
        fired = False

        def __iter__(self):
            def gen():
                yield from list.__iter__(self)
                if not RacyList.fired:
                    RacyList.fired = True
                    list.append(self, late)
                    ledger._dirty = True
            return gen()

    ledger._events = RacyList(ledger._events)
    ledger._dirty = True  # the writer's invalidation is in flight
    assert ledger.count() == 2           # the writer's row is never lost


# --- finding 4: allowlisted observation schema ---------------------------------


def test_export_allowlists_unknown_values():
    """Vera #642-4: an inert unknown status and error-type marker survived
    verbatim even though result_category was allowlisted."""
    mod = load_plugin_module("lgc_export_schema")
    ledger = mod.EventLedger()
    ledger.record("post_tool_call",
                  {"tool_name": "zz-tool", "tool_call_id": "c1",
                   "session_id": "s", "task_id": "k", "turn_id": "t1",
                   "status": "zz-status-marker",
                   "error_type": "zz-error-marker"})
    exported = ledger.export()
    blob = json.dumps(exported, default=str)
    assert "zz-status-marker" not in blob
    assert "zz-error-marker" not in blob
    assert "zz-tool" not in blob         # raw tool name is not exported
    assert exported[0]["status"] == "unknown"
    assert exported[0]["error_type"] == "unknown"
    assert exported[0]["tool_category"] == "other"


# --- related config issues ------------------------------------------------------


def test_fractional_and_infinite_config_rejected():
    """Vera #642 config: max_events=1.9 was accepted as 1 and infinity raised
    OverflowError."""
    mod = load_plugin_module("lgc_cfg_numeric")
    ctx = FakeCtx({"loop_guard.enabled": True, "loop_guard.max_events": 1.9})
    mod.register(ctx)
    assert ctx.loop_guard_status["mode"] == "disabled"
    assert "max_events" in ctx.loop_guard_status["invalid_keys"]

    ctx2 = FakeCtx({"loop_guard.enabled": True,
                    "loop_guard.max_events": float("inf")})
    mod.register(ctx2)  # must not raise
    assert ctx2.loop_guard_status["mode"] == "disabled"
    assert "max_events" in ctx2.loop_guard_status["invalid_keys"]


def test_null_and_unreadable_config_are_distinct_from_absent():
    """Vera #642 config: explicit null and a failed secondary read were
    treated as absent; valid overrides were listed as defaults."""
    mod = load_plugin_module("lgc_cfg_null")
    ctx = FakeCtx({"loop_guard.enabled": True, "loop_guard.max_events": None})
    mod.register(ctx)
    status = ctx.loop_guard_status
    assert status["mode"] == "observe"   # null is not invalid: default applies
    assert "explicit_null" in status.get("notes", {}).get("max_events", "")

    ctx2 = FakeCtx({"loop_guard.enabled": True, "loop_guard.max_events": 100})
    mod.register(ctx2)
    applied = ctx2.loop_guard_status["defaults_applied"]
    assert "max_events" not in applied   # an override is not a default

    class ExplodingSecondary(FakeCtx):
        def __init__(self):
            super().__init__({"loop_guard.enabled": True})
            self._first = True

        def get_config(self, key, default=None):
            if self._first and key == "loop_guard.enabled":
                self._first = False
                return True
            raise RuntimeError("config backend down mid-read")

    ctx3 = ExplodingSecondary()
    mod.register(ctx3)
    assert ctx3.loop_guard_status["mode"] == "observe"
    assert "unreadable" in json.dumps(ctx3.loop_guard_status.get("notes", {}))


def test_manifest_advertises_only_used_config_keys():
    """Vera #642 config: plugin.yaml advertised an unused key."""
    text = (REPO_ROOT / "plugins" / "loop-guard" / "plugin.yaml").read_text()
    assert "capture_tool_args" not in text