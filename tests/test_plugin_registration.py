"""Plugin scaffold registration: real load in an isolated HERMES_HOME + unit checks.

Phase 2A additions: true opt-out (disabled retains nothing), strict config
validation with sanitized status, real PluginContext config reading, ownership
identity and pairing.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harness.isolation import ProcessRegistry, isolated_home, scrubbed_env
from tests.conftest import installed_workspace


class FakeCtx:
    """Minimal PluginContext double: records hooks, serves defaults."""

    profile_name = "test-profile"

    def __init__(self, config: dict | None = None):
        self.hooks: dict[str, object] = {}
        self.config = config or {}

    def get_config(self, key, default=None):
        return self.config.get(key, default)

    def register_hook(self, name, cb, **kw):
        self.hooks[name] = cb
        return object()


def _load_plugin():
    from tests.conftest import load_plugin_module
    return load_plugin_module()


def test_registers_three_hooks_when_enabled_and_none_when_disabled():
    mod = _load_plugin()
    ctx = FakeCtx()
    mod.register(ctx)
    # TRUE OPT-OUT: disabled registers NO hooks at all — the dispatcher never
    # invokes loop-guard, so observation cannot veto even on a timeout.
    assert ctx.hooks == {}
    assert ctx.loop_guard_ledger.count() == 0
    assert ctx.loop_guard_status["mode"] == "disabled"

    enabled = FakeCtx({"loop_guard.enabled": True})
    mod.register(enabled)
    assert sorted(enabled.hooks) == ["on_session_end", "post_tool_call",
                                     "pre_tool_call"]
    result = enabled.hooks["pre_tool_call"](tool_name="terminal", args={"command": "ls"},
                                            session_id="s", turn_id="t", task_id="k",
                                            tool_call_id="c", api_request_id="r",
                                            conversation_id="conv")
    assert result is None, "observe-only scaffold must not veto by default"
    ledger = enabled.loop_guard_ledger
    # Enabled observation captures exactly one sanitized event.
    assert ledger.count() == 1
    enabled.hooks["post_tool_call"](tool_name="terminal", args={"command": "ls"},
                                    status="ok", session_id="s")
    assert ledger.count() == 2


def test_ledger_sanitizes_raw_argument_values():
    mod = _load_plugin()
    ctx = FakeCtx({"loop_guard.enabled": True})
    mod.register(ctx)
    ctx.hooks["pre_tool_call"](tool_name="read_file",
                               args={"path": "/home/secret/private.txt", "limit": 10},
                               session_id="s", turn_id="t", task_id="k", tool_call_id="c")
    blob = json.dumps(list(ctx.loop_guard_ledger.events()), default=str)
    assert "private.txt" not in blob
    assert "/home/secret" not in blob


def test_enabled_still_abstains_with_null_policy():
    """Phase 2A has no detector: even when enabled, enforcement is inert."""
    mod = _load_plugin()
    ctx = FakeCtx({"loop_guard.enabled": True})
    mod.register(ctx)
    for i in range(6):
        out = ctx.hooks["pre_tool_call"](tool_name="t_edit", args={"target": "tgt-a", "i": i},
                                         session_id="s", turn_id="t", task_id="k",
                                         tool_call_id=f"c{i}")
        assert out is None
    assert ctx.loop_guard_ledger.count() == 6


def test_callback_never_raises_into_a_fail_closed_hook():
    mod = _load_plugin()

    class ExplodingCtx(FakeCtx):
        def get_config(self, key, default=None):
            raise RuntimeError("config backend down")

    ctx = ExplodingCtx()
    mod.register(ctx)
    # Unreadable config -> safe disable -> NO hooks registered, so the
    # fail-closed dispatcher surface is never even exposed to loop-guard.
    assert ctx.hooks == {}
    assert ctx.loop_guard_status["mode"] == "disabled"

    # An exploding enabled context still yields no directive: every hook body
    # is exception-safe (the core turns raises into a synthetic block).
    class ExplodingEnabled(FakeCtx):
        def __init__(self):
            super().__init__({"loop_guard.enabled": True})
            self._first = True

        def get_config(self, key, default=None):
            if self._first and key == "loop_guard.enabled":
                self._first = False
                return True
            raise RuntimeError("config backend down mid-read")

    ctx2 = ExplodingEnabled()
    mod.register(ctx2)
    assert sorted(ctx2.hooks) == ["on_session_end", "post_tool_call",
                                  "pre_tool_call"]
    assert ctx2.hooks["pre_tool_call"](tool_name="t", args=None, session_id="s") is None
    assert ctx2.hooks["post_tool_call"](tool_name="t", args=None, status="ok") is None
    ctx2.hooks["on_session_end"](session_id="s", task_id="k", turn_id="t")


def test_ledger_bounds_and_expiry():
    mod = _load_plugin()
    t = {"abs": 1000.0, "mono": 1000.0}
    ledger = mod.EventLedger(max_events=3, ttl_s=10.0,
                             clock=lambda: t["abs"], monotonic=lambda: t["mono"])
    for i in range(6):
        t["abs"] += 1.0
        t["mono"] += 1.0
        ledger.record("pre_tool_call", {"tool_name": "t", "args": {"i": i},
                                        "tool_call_id": f"c{i}"},
                      monotonic_now=t["mono"])
    assert ledger.count() <= 3
    assert ledger.dropped_overflow >= 1
    # Expiry: jump past the TTL and every record must be dropped.
    t["abs"] += 100.0
    t["mono"] += 100.0
    ledger.record("pre_tool_call", {"tool_name": "t", "args": {"i": 9},
                                    "tool_call_id": "c9"},
                  monotonic_now=t["mono"])
    assert ledger.count() == 1
    assert ledger.dropped_expired >= 3


def test_identity_keying_separates_children_from_owner():
    mod = _load_plugin()
    ledger = mod.EventLedger()
    owner = {"session_id": "s1", "turn_id": "1", "task_id": "k", "conversation_id": "c1"}
    child = {"session_id": "s2", "turn_id": "1", "task_id": "k", "conversation_id": "c2"}
    ledger.record("pre_tool_call", {"tool_name": "t", **owner})
    ledger.record("pre_tool_call", {"tool_name": "t", **child})
    keys = {e["ownership"] for e in ledger.events()}
    assert len(keys) == 2, "child and owner must not share ledger identity"


@pytest.mark.skipif(installed_workspace() is None, reason="installed Hermes workspace not found")
def test_real_plugin_manager_loads_and_delivers_in_isolated_home():
    """The strongest feasibility check: real discovery + real hook delivery
    + real PluginContext config reading, all inside a disposable HERMES_HOME."""
    src = installed_workspace()
    reg = ProcessRegistry()
    try:
        with isolated_home() as iso:
            home = Path(iso.env["HERMES_HOME"])
            (home / "config.yaml").write_text(
                "plugins:\n"
                "  enabled:\n"
                "    - loop-guard\n"
                "  hook_callback_timeout: 0.25\n"
                "  entries:\n"
                "    loop-guard:\n"
                "      settings:\n"
                "        loop_guard:\n"
                "          enabled: true\n")
            env = dict(iso.env)
            env["HERMES_SRC"] = src
            env["LOOP_GUARD_REPO"] = str(REPO_ROOT)
            env["PYTHONPATH"] = os.pathsep.join(
                p for p in (str(REPO_ROOT), src, env.get("PYTHONPATH", "")) if p)
            proc = reg.spawn([sys.executable, str(REPO_ROOT / "tests" / "_probe_child.py")],
                             env, iso.workdir, timeout=120.0)
            assert proc.returncode == 0, proc.stderr[-2000:]
            out = json.loads(proc.stdout.strip().splitlines()[-1])
    finally:
        reg.cleanup()

    assert out["ok"] is True
    entry = out.get("loop_guard_entry")
    assert entry is not None, out["loaded_plugins"]
    assert entry["enabled"] is True, entry
    assert entry["error"] in (None, ""), entry
    assert out["has_pre_tool_call"] and out["has_post_tool_call"] and out["has_on_session_end"]
    assert out["invoke_results"] == [], "inert plugin must yield no directive"
    assert out["invoke_results_post"] == []

    # Real PluginContext config reading (enabled via config.yaml, not FakeCtx).
    status = out.get("real_ctx_status") or {}
    assert status.get("mode") == "observe", status
    assert status.get("enabled") is True, status
    assert out["real_ctx_ledger_count_before"] == 0
    assert out["real_ctx_ledger_count_after"] == 1, "enabled observation must capture"
    assert out["raw_arg_values_leaked"] is False
    assert out["signature_value_independent"] is True
    assert out["signature_key_sensitive"] is True
    assert out["pair_id_present"] is True
    assert out["identity_complete"] is True

    # Vera #473 finding 1: the real dispatcher VETOS a stalled callback on
    # the legacy fail-closed pre_tool_call surface, but the same stall on the
    # typed observe phase yields NO directive — and loop-guard registers its
    # observation with sdk_phase="observe", so it can never veto.
    assert out["stall_fail_closed_directives"], out
    assert all(d.get("action") == "block" for d in out["stall_fail_closed_directives"])
    assert out["stall_observe_directives"] == [], out

    # Vera #481 correction 1: the ACTUAL registered callback with the ledger
    # clock gated before lock acquisition — no directive, and the tool path
    # bounded by the configured 0.25 s callback timeout, NOT the 30 s delivery
    # deadline an unacknowledged SDK observe callback costs; the repeat while
    # the worker is abandoned also emits no candidate veto.
    assert out["gated_observe_directives"] == [], out
    assert out["gated_observe_elapsed_s"] < 2.0, out
    assert out["gated_repeat_directives"] == [], out
    assert out["gated_repeat_elapsed_s"] < 2.0, out

    # True opt-out through the same module: disabled retains nothing AND
    # registers no hooks at all (the dispatcher surface is never exposed).
    assert out["disabled_hooks_registered"] == []
    assert out["disabled_ledger_count"] == 0
    assert out["disabled_status_mode"] == "disabled"

    # Vera #642 config finding: an invalid real-host config load safely
    # disables with a sanitized reason and no raw-value echo.
    assert out["invalid_real_mode"] == "disabled", out
    assert out["invalid_real_invalid_keys"] == ["max_events"], out
    assert out["invalid_real_hooks"] == [], out
    assert out["invalid_real_echoed_raw"] is False, out
