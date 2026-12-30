"""Child probe executed inside the isolated HERMES_HOME (no production state).

Proves, through the REAL plugin delivery path, that the Phase 2A scaffold:
  * is discovered and loaded from ``$HERMES_HOME/plugins`` (opt-in via config),
  * registers its hooks,
  * reads its ENABLED configuration through the real PluginContext.get_config
    (not a FakeCtx default),
  * is inert on directives (``invoke_hook`` returns none) while observing,
  * captures sanitized events into the bounded ledger when enabled,
  * retains NOTHING when disabled (true opt-out), and
  * never touches the network.

Prints one JSON object on stdout; the test asserts on it.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ["LOOP_GUARD_REPO"])
sys.path.insert(0, str(REPO))
sys.path.insert(0, os.environ["HERMES_SRC"])

from harness.isolation import NetworkGuard  # noqa: E402

out = {"hermes_home": os.environ.get("HERMES_HOME"), "ok": False}

with NetworkGuard():
    from hermes_cli import plugins as hp  # noqa: E402
    from hermes_cli.plugins_context import PluginContext  # noqa: E402

    manager = hp.get_plugin_manager()
    manager.discover_and_load(force=True)
    registry = getattr(manager, "_plugins", {}) or {}
    loaded = []
    for key, p in registry.items():
        manifest = getattr(p, "manifest", None)
        loaded.append({"key": key,
                       "name": getattr(manifest, "name", None),
                       "enabled": bool(getattr(p, "enabled", False)),
                       "error": getattr(p, "error", None)})
    out["loaded_plugins"] = sorted(str(d["name"] or d["key"]) for d in loaded)
    out["loop_guard_entry"] = next((d for d in loaded
                                    if "loop-guard" in str(d["name"] or d["key"])), None)
    out["has_pre_tool_call"] = bool(manager.has_hook("pre_tool_call"))
    out["has_post_tool_call"] = bool(manager.has_hook("post_tool_call"))
    out["has_on_session_end"] = bool(manager.has_hook("on_session_end"))

    # Real delivery path: an observe-only plugin must return no directive.
    results = manager.invoke_hook(
        "pre_tool_call", tool_name="terminal", args={"command": "echo hi"},
        task_id="t_probe", session_id="s_probe", tool_call_id="c1", turn_id="turn1",
        api_request_id="r1", middleware_trace=[], conversation_id="conv1")
    out["invoke_results"] = [r for r in results if r is not None]

    results_post = manager.invoke_hook(
        "post_tool_call", tool_name="terminal", args={"command": "echo hi"},
        status="ok", error_type="", session_id="s_probe", turn_id="turn1")
    out["invoke_results_post"] = [r for r in results_post if r is not None]

    # Real PluginContext config reading: build a context exactly as the loader
    # does (plugins_loader.py: PluginContext(manifest, manager)) for the loaded
    # loop-guard manifest, re-run register against it, and capture the hooks.
    # Hermes itself has a tests package. Load the local helper by file,
    # not by its ambiguous top-level package name.
    import importlib.util
    helper_spec = importlib.util.spec_from_file_location(
        "_loop_guard_probe_helpers", REPO / "tests" / "conftest.py")
    assert helper_spec is not None and helper_spec.loader is not None
    helpers = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helpers)
    load_plugin_module = helpers.load_plugin_module
    mod = load_plugin_module("loop_guard_probe",
                             plugin_dir=Path(os.environ["HERMES_HOME"]) / "plugins" / "loop-guard")
    entry = next((p for p in registry.values()
                  if "loop-guard" in str(getattr(getattr(p, "manifest", None), "name", ""))), None)
    real_ctx = PluginContext(entry.manifest, manager) if entry is not None else None
    hooks: dict = {}
    if real_ctx is not None:
        real_ctx.register_hook = lambda name, cb, **kw: hooks.__setitem__(name, cb)
        mod.register(real_ctx)
        out["real_ctx_status"] = getattr(real_ctx, "loop_guard_status", None)
        out["real_ctx_ledger_count_before"] = real_ctx.loop_guard_ledger.count()
        hooks["pre_tool_call"](tool_name="terminal",
                               args={"command": "echo secret-value", "path": "/private/x"},
                               session_id="s_probe", turn_id="turn1",
                               task_id="t_probe", tool_call_id="c1",
                               conversation_id="conv1")
        events = list(real_ctx.loop_guard_ledger.events())
        out["real_ctx_ledger_count_after"] = len(events)
        blob = json.dumps(events, default=str)
        out["raw_arg_values_leaked"] = ("secret-value" in blob) or ("/private/x" in blob)
        out["signature_value_independent"] = events[0]["signature"] == mod.normalized_signature(
            "terminal", {"command": "zzz", "path": "yyy"})
        out["signature_key_sensitive"] = events[0]["signature"] != mod.normalized_signature(
            "terminal", {"command": "zzz"})
        out["pair_id_present"] = bool(events[0].get("pair_id"))
        out["identity_complete"] = events[0].get("identity_complete")

    # Vera #481 correction 1 control: the ACTUAL registered plugin callback
    # (real PluginContext registration -> SdkCallback-wrapped, manager-tracked)
    # with the ledger clock GATED before lock acquisition. The tool path must
    # be bounded by the configured callback timeout (0.25 s — not the 30 s
    # delivery deadline an unacknowledged SDK callback costs), emit NO
    # directive, and a repeat while the worker is abandoned must also emit no
    # candidate veto. Elapsed time is measured, not just directive shape.
    # Runs BEFORE the synthetic stall controls below: the manager accumulates
    # hooks, and a later fail-closed raw stall would otherwise contribute its
    # own block directive to these measurements.
    if entry is not None:
        import threading as _threading
        import time as _time

        gate = _threading.Event()
        obs_ctx = PluginContext(entry.manifest, manager)
        mod.register(obs_ctx)  # real registration path (wrapping + tracking)
        gated_ledger = obs_ctx.loop_guard_ledger
        gated_ledger._clock = lambda: gate.wait(30.0) and 0.0
        gated_ledger._monotonic = lambda: gate.wait(30.0) and 0.0
        t0 = _time.monotonic()
        gated = manager.invoke_hook(
            "pre_tool_call", tool_name="terminal", args={"command": "true"},
            task_id="t481", session_id="s481", tool_call_id="c481",
            turn_id="turn481", api_request_id="r481", conversation_id="conv481")
        out["gated_observe_directives"] = [r for r in gated if r is not None]
        out["gated_observe_elapsed_s"] = round(_time.monotonic() - t0, 3)
        # Repeat while the first worker is still gated/abandoned.
        t1 = _time.monotonic()
        repeat = manager.invoke_hook(
            "pre_tool_call", tool_name="terminal", args={"command": "true"},
            task_id="t481", session_id="s481", tool_call_id="c481",
            turn_id="turn481", api_request_id="r481", conversation_id="conv481")
        out["gated_repeat_directives"] = [r for r in repeat if r is not None]
        out["gated_repeat_elapsed_s"] = round(_time.monotonic() - t1, 3)
        gate.set()  # release the gated daemon worker before the probe exits

    # Vera #473 finding 1 control, through the REAL dispatcher: the same
    # bounded stall WITHOUT the observe phase is vetoed on timeout (the
    # fail-closed pre_tool_call semantics); WITH the observe phase the
    # callback yields NO directive (skip/unsinspectable paths add nothing for
    # pre_tool_call) — and loop-guard registers its observation with
    # sdk_phase="observe", so a slow/abandoned observer cannot veto.
    import time as _time

    def _stall_raw(tool_name="", args=None, **kw):
        _time.sleep(1.0)
        return {"action": "block", "message": "stalled"}

    def _stall_observe(tool_name="", args=None, **kw):
        _time.sleep(1.0)
        return None  # the loop-guard observe shape: never a directive

    if entry is not None:
        probe_ctx = PluginContext(entry.manifest, manager)
        # Observe-phase control FIRST (only this stall is registered): no
        # directive is ever produced, however slow the callback is.
        probe_ctx.register_hook("pre_tool_call", _stall_observe,
                                sdk_phase="observe")
        observe = manager.invoke_hook(
            "pre_tool_call", tool_name="terminal", args={"command": "true"},
            task_id="t_probe", session_id="s_probe", tool_call_id="c_stall2",
            turn_id="turn1", api_request_id="r_stall2", conversation_id="conv1")
        out["stall_observe_directives"] = [r for r in observe if r is not None]
        # Legacy fail-closed control: the same stall WITHOUT the observe phase
        # IS vetoed on timeout.
        probe_ctx.register_hook("pre_tool_call", _stall_raw)
        stalled = manager.invoke_hook(
            "pre_tool_call", tool_name="terminal", args={"command": "true"},
            task_id="t_probe", session_id="s_probe", tool_call_id="c_stall",
            turn_id="turn1", api_request_id="r_stall", conversation_id="conv1")
        out["stall_fail_closed_directives"] = [r for r in stalled if r is not None]

    # True opt-out: a second registration against a disabled context retains
    # nothing at all and registers NO hooks (the dispatcher surface is never
    # exposed, so observation cannot veto even on a callback timeout).
    class DisabledCtx:
        profile_name = "probe-disabled"

        def __init__(self):
            self.hooks = {}

        def get_config(self, key, default=None):
            return default  # enabled absent -> default False

        def register_hook(self, name, cb, **kw):
            self.hooks[name] = cb
            return None

    disabled_ctx = DisabledCtx()
    mod.register(disabled_ctx)
    out["disabled_hooks_registered"] = sorted(disabled_ctx.hooks)
    if "pre_tool_call" in disabled_ctx.hooks:
        disabled_ctx.hooks["pre_tool_call"](tool_name="terminal", args={"command": "ls"},
                                            session_id="s", turn_id="t", task_id="k",
                                            tool_call_id="c", conversation_id="conv")
        disabled_ctx.hooks["post_tool_call"](tool_name="terminal", args={"command": "ls"},
                                             status="ok", session_id="s")
    disabled_ledger = getattr(disabled_ctx, "loop_guard_ledger", None)
    out["disabled_ledger_count"] = disabled_ledger.count() if disabled_ledger else -1
    out["disabled_status_mode"] = (getattr(disabled_ctx, "loop_guard_status", {}) or {}).get("mode")

    # Vera #642 config finding: an INVALID real-host config load through the
    # real PluginContext.get_config path (config.yaml is re-read per call):
    # safely disables, reports the sanitized reason code and never echoes the
    # raw value. Complements the disabled-load control above.
    if entry is not None:
        (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
            "plugins:\n"
            "  enabled:\n"
            "    - loop-guard\n"
            "  hook_callback_timeout: 0.25\n"
            "  entries:\n"
            "    loop-guard:\n"
            "      settings:\n"
            "        loop_guard:\n"
            "          enabled: true\n"
            "          max_events: \"abc\"\n")
        bad_ctx = PluginContext(entry.manifest, manager)
        bad_hooks: dict = {}
        bad_ctx.register_hook = lambda name, cb, **kw: bad_hooks.__setitem__(name, cb)
        mod.register(bad_ctx)
        bad_status = getattr(bad_ctx, "loop_guard_status", {}) or {}
        out["invalid_real_mode"] = bad_status.get("mode")
        out["invalid_real_invalid_keys"] = sorted(bad_status.get("invalid_keys", []))
        out["invalid_real_hooks"] = sorted(bad_hooks)
        out["invalid_real_echoed_raw"] = "abc" in json.dumps(bad_status, default=str)

    out["ok"] = True

print(json.dumps(out))