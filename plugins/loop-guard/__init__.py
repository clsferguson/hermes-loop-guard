"""Loop Guard — Phase 2A observe-only plugin scaffold (hardened foundations).

Registers ``pre_tool_call`` / ``post_tool_call`` / ``on_session_end`` hooks that
capture **sanitized** event records into a bounded, identity-keyed ledger.

Phase 2A scope (and its limits):

* **True opt-out.** ``loop_guard.enabled`` defaults to ``false``; when disabled
  the plugin registers **no hooks at all** — the dispatcher never invokes
  loop-guard, so observation cannot veto even on a timeout. The ledger and
  sanitized status remain exposed for harness introspection and record
  NOTHING.
* **Opt-in observe-only.** When enabled, events are captured and the policy is
  :class:`~.policy.NullPolicy` — an interface stub that always abstains. No
  detector, no enforcement yet. Admission is NON-BLOCKING: under ledger-lock
  contention the event is dropped and counted, so the callback completes inside
  any supported timeout. Coverage is explicit: a contended drop is unobserved,
  never blocking.
* **Pinned fail-open observation surface (Vera #473 finding 1, #481
  correction 1).** The ``pre_tool_call`` callback is registered with
  ``sdk_phase="observe"``, the installed dispatcher's typed observe phase:
  ``_fails_closed`` exempts an observe-phase ``SdkCallback`` from the
  fail-CLOSED ``pre_tool_call`` semantics, so a slow or abandoned loop-guard
  callback is skipped on timeout and never turned into a synthetic block (the
  legacy fail-closed hook at ``plugins_dispatch.py:66`` no longer applies to
  this surface). The observe-phase callback receives the projected
  ``ToolProposed`` event plus the session id; every hook body still swallows
  its own exceptions and returns ``None``.
* **Delivery acknowledged at entry (#481 correction 1).** The pinned
  dispatcher acks a RAW callback's delivery token immediately and waits
  ``max(timeout, 30s)`` for an ``SdkCallback``'s ack; the in-process SDK
  wrapper only acks via ``event_delivered()``, which the declared-plugin
  activation path calls but a direct ``register_hook(..., sdk_phase=...)``
  registration does not. Without an entry ack a gated observe worker cost the
  full 30 s delivery deadline instead of the configured callback timeout. The
  callback therefore acks delivery itself at entry (a no-op outside a
  dispatcher context), so the observe surface both cannot veto and respects
  bounded tool-path latency.
* **Strict config validation.** Bool-string coercion, finite TTL, hard bounds on
  memory/limits. Any invalid configuration safely DISABLES the plugin and is
  reported through a sanitized status dict (key names + reason codes only, never
  raw values). Absent, explicit-null and unreadable keys are distinguished:
  null/unreadable take defaults and surface sanitized notes, so an
  invalid-looking load is never confused with a missing key (Vera #642).
* **Bounded hot path.** No network, no disk, no unbounded lock, no inference
  inside a callback: admission takes the lock without waiting, eviction is
  incremental prefix work, snapshots rebuild lazily on read and the observe
  window is computed only for policies that declare ``needs_window``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from .ledger import (EventLedger, FIELD_BOUND_S, LOCK_TIMEOUT_HARD_S,  # re-exported for tests
                     MAX_EVENTS_HARD, TTL_HARD_S, identity_of,
                     normalized_signature, target_alias, target_alias_with_info,
                     tool_category)
from .policy import NullPolicy, Policy

try:  # pragma: no cover - depends on the installed runtime being importable
    from hermes_cli.plugin_sdk.delivery import event_delivered as _sdk_event_delivered
except Exception:  # harness doubles: no dispatcher context, the ack is a no-op
    _sdk_event_delivered = None


def _ack_delivery() -> None:
    """Ack the dispatcher's delivery token at callback entry (Vera #481-1).

    The pinned dispatcher sets ``on_event_delivered`` to a completion token
    and waits ``max(callback_timeout, 30s)`` for an SDK callback's ack
    (``plugins_dispatch.py``); the in-process ``SdkCallback`` wrapper
    (``plugin_sdk/delivery.py``) never acks for a direct
    ``register_hook(..., sdk_phase=...)`` registration — only the declared
    plugin activation path does. A gated observe worker would therefore cost
    the full delivery deadline instead of the configured callback timeout.
    Acking at entry keeps tool-path latency bounded; outside a dispatcher
    context (harness doubles) the ack is a no-op.
    """
    if _sdk_event_delivered is None:
        return
    try:
        _sdk_event_delivered()
    except Exception:
        pass

# Per-hook record categories. post_tool_call carries the core's own status.
_CATEGORY_BY_STATUS = {
    "ok": "ok",
    "error": "error",
    "blocked": "blocked",
    "denied": "denied",
    "rejected": "rejected",
    "pending": "pending",
    "timeout": "timeout",
    "cancelled": "cancelled",
}

_DEFAULTS = {"enabled": False, "max_events": 512, "ttl_s": 3600.0,
             "lock_timeout_s": 0.05}

_UNSET = object()


def _read_config(ctx: Any, key: str) -> Tuple[str, Any]:
    """Read one config key, distinguishing all four states (Vera #642 cfg).

    Returns ``(state, value)`` with state in ``"absent"`` (the getter reports
    no value), ``"null"`` (explicit null — present but unset), ``"unreadable"``
    (the getter raised) or ``"value"``. Absence applies the default silently;
    null/unreadable apply the default but are surfaced as sanitized notes, so
    an invalid-looking load is never confused with a missing key.
    """
    try:
        getter = getattr(ctx, "get_config", None)
        if getter is None:
            return "absent", _UNSET
        value = getter(key, _UNSET)
        if value is _UNSET:
            return "absent", _UNSET
        if value is None:
            return "null", None
        return "value", value
    except Exception:
        return "unreadable", _UNSET


def _as_bool(value: Any) -> Optional[bool]:
    """Strict bool coercion: real bools and the strings true/false/1/0 only."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1"):
            return True
        if lowered in ("false", "0"):
            return False
    return None


def _as_bounded_int(value: Any, low: int, high: int) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None  # 1.9 is not an int: reject, never truncate to 1 (#642 cfg)
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None  # infinity/NaN raise OverflowError through int() (#642 cfg)
    if isinstance(value, str) and not value.strip().lstrip("-").isdigit():
        return None
    return number if low <= number <= high else None


def _as_finite_float(value: Any, low: float, high: float) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number if low <= number <= high else None


def resolve_config(ctx: Any) -> Dict[str, Any]:
    """Validate plugin config strictly; invalid configuration safely disables.

    Returns ``{"enabled", "max_events", "ttl_s", "lock_timeout_s", "status"}``
    where ``status`` is a sanitized dict (reason codes, notes and key names
    only, never raw values). Absent keys take their defaults; explicit null
    and unreadable keys also take their defaults but are surfaced as notes
    (``explicit_null``/``unreadable``) so the three states stay distinct
    (Vera #642 config finding). ``defaults_applied`` lists ONLY keys that
    actually received a default — never a valid override.
    """
    reasons: Dict[str, str] = {}
    notes: Dict[str, str] = {}

    def _note(state: str, key: str, default: Any) -> Any:
        """Default for a non-value state, recording a sanitized note."""
        if state == "null":
            notes[key] = "explicit_null"
        elif state == "unreadable":
            notes[key] = "unreadable"
        return default

    enabled_state, enabled_raw = _read_config(ctx, "loop_guard.enabled")
    if enabled_state == "value":
        enabled = _as_bool(enabled_raw)
        if enabled is None:
            reasons["enabled"] = "not_boolean"
            enabled = _DEFAULTS["enabled"]
    else:
        enabled = _note(enabled_state, "enabled", _DEFAULTS["enabled"])

    max_state, max_raw = _read_config(ctx, "loop_guard.max_events")
    if max_state == "value":
        max_events = _as_bounded_int(max_raw, 1, MAX_EVENTS_HARD)
        if max_events is None:
            reasons["max_events"] = "out_of_range_or_not_int"
            max_events = _DEFAULTS["max_events"]
    else:
        max_events = _note(max_state, "max_events", _DEFAULTS["max_events"])

    ttl_state, ttl_raw = _read_config(ctx, "loop_guard.ttl_s")
    if ttl_state == "value":
        ttl_s = _as_finite_float(ttl_raw, 0.0, TTL_HARD_S)
        if ttl_s is None:
            reasons["ttl_s"] = "nonfinite_or_out_of_range"
            ttl_s = _DEFAULTS["ttl_s"]
    else:
        ttl_s = _note(ttl_state, "ttl_s", _DEFAULTS["ttl_s"])

    lock_state, lock_raw = _read_config(ctx, "loop_guard.lock_timeout_s")
    if lock_state == "value":
        lock_timeout = _as_finite_float(lock_raw, 0.0, LOCK_TIMEOUT_HARD_S)
        if lock_timeout is None:
            reasons["lock_timeout_s"] = "nonfinite_or_out_of_range"
            lock_timeout = _DEFAULTS["lock_timeout_s"]
    else:
        # NOTE: lock_timeout_s bounds the cleanup/finalizer lock wait only —
        # admission is NON-BLOCKING and never waits out this timeout (#642).
        lock_timeout = _note(lock_state, "lock_timeout_s",
                             _DEFAULTS["lock_timeout_s"])

    # Any invalid configuration key safely disables the plugin.
    if reasons:
        enabled = False

    status = {
        "plugin": "loop-guard",
        "enabled": bool(enabled),
        "mode": "observe" if enabled else "disabled",
        "invalid_keys": sorted(reasons),
        "reasons": reasons,
        "notes": notes,
        "defaults_applied": sorted(k for k, s in
                                   (("max_events", max_state),
                                    ("ttl_s", ttl_state),
                                    ("lock_timeout_s", lock_state))
                                   if s != "value"),
    }
    return {"enabled": bool(enabled), "max_events": max_events, "ttl_s": ttl_s,
            "lock_timeout_s": lock_timeout, "status": status}


def register(ctx: Any) -> None:
    config = resolve_config(ctx)
    enabled: bool = config["enabled"]
    profile = str(getattr(ctx, "profile_name", "") or "")

    ledger = EventLedger(max_events=config["max_events"], ttl_s=config["ttl_s"],
                         lock_timeout_s=config["lock_timeout_s"])
    policy: Policy = NullPolicy()
    status = dict(config["status"])
    status["profile"] = profile

    def _identity_payload(tool_name: str = "", args: Any = None, **kw: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"tool_name": tool_name, "args": args}
        payload.update({k: v for k, v in kw.items() if k in
                        ("task_id", "session_id", "tool_call_id", "turn_id",
                         "api_request_id", "conversation_id")})
        return payload

    def _payload_from_call(args: tuple, kw: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize both delivery shapes into one identity payload.

        The real dispatcher delivers the typed SDK observe phase:
        ``callback(ToolProposed event, session_id)``. Harness doubles and unit
        tests call the raw callback with keyword arguments. Both shapes carry
        the same delivered identity fields; anything absent stays absent and
        the ledger abstains from correlation claims.
        """
        if args and not isinstance(args[0], dict):
            ev = args[0]
            payload: Dict[str, Any] = {"tool_name": str(getattr(ev, "tool_name", "") or ""),
                                       "args": getattr(ev, "args", None)}
            for field in ("task_id", "session_id", "tool_call_id", "turn_id",
                          "api_request_id", "conversation_id"):
                value = getattr(ev, field, None)
                if value:
                    payload[field] = str(value)
            if len(args) > 1 and args[1]:
                payload.setdefault("session_id", str(args[1]))
            return payload
        return dict(kw)

    def _pre_tool_call(*args: Any, **kw: Any) -> Optional[Dict[str, Any]]:
        if not enabled:
            return None  # true opt-out: no observation, no retention, no directive
        _ack_delivery()  # bounded tool-path latency for the observe surface (#481-1)
        try:
            payload = _identity_payload(**_payload_from_call(args, kw))
            event = ledger.record("pre_tool_call", payload, profile=profile)
            if event is None:
                return None  # contention drop (counted); never block on a lock
            identity = identity_of(payload, profile)
            # The window scan is computed ONLY for policies that declare they
            # need it (Phase 2A NullPolicy abstains without looking) — the
            # observe hot path stays O(1) regardless of ledger size.
            window = (ledger.window_for(identity)
                      if getattr(policy, "needs_window", False) else [])
            context = {"mode": "observe", "enabled": True,
                       "identity_complete": identity.complete}
            return policy.decide(window, context)
        except Exception:
            # The observe phase is exempt from the fail-closed veto, but a
            # raising callback is still inert: never synthesise a directive.
            return None

    def _post_tool_call(tool_name: str = "", args: Any = None, status: str = "",
                        error_type: str = "", **kw: Any) -> Optional[Dict[str, Any]]:
        if not enabled:
            return None  # true opt-out: post events are retained only when opted in
        try:
            payload = _identity_payload(tool_name, args, **kw)
            payload["status"] = status
            payload["error_type"] = error_type
            ledger.record("post_tool_call", payload, profile=profile,
                          result_category=_CATEGORY_BY_STATUS.get(str(status), "unknown"))
            return None  # observe-only never vetoes on the post path
        except Exception:
            return None

    def _on_session_end(**kw: Any) -> None:
        if not enabled:
            return None
        try:
            # Turn-scoped expiry: the core's on_session_end fires once per TURN
            # and always carries session_id/turn_id, so only the ending
            # turn's events (and their dedupe state) are dropped. Concurrent
            # sessions, later turns and task-sharing sessions are preserved;
            # a task-only finalization abstains (ledger.end_session).
            ledger.end_session(session_id=str(kw.get("session_id") or ""),
                               task_id=str(kw.get("task_id") or ""),
                               turn_id=str(kw.get("turn_id") or ""),
                               profile=profile)
        except Exception:
            pass

    if enabled:
        # True opt-out: when disabled, register NO hooks at all — the
        # dispatcher never invokes loop-guard, so observation cannot veto
        # even on a callback timeout. The pre_tool_call registration uses the
        # typed SDK observe phase: the installed dispatcher's _fails_closed
        # exempts observe-phase SdkCallbacks from the fail-CLOSED pre_tool_call
        # veto, so a slow/abandoned observer is skipped, never blocks, and the
        # callback's own entry delivery-ack keeps the tool path inside the
        # configured callback timeout instead of the 30 s delivery deadline
        # (Vera #473 finding 1, #481 correction 1; docs/errata.md E-1/E-8/E-9).
        ctx.register_hook("pre_tool_call", _pre_tool_call, sdk_phase="observe")
        ctx.register_hook("post_tool_call", _post_tool_call)
        ctx.register_hook("on_session_end", _on_session_end)

    # Expose ledger + sanitized status for the isolated harness (observation
    # only; no tool, no enforcement surface is registered in Phase 2A).
    try:
        ctx.loop_guard_ledger = ledger  # type: ignore[attr-defined]
        ctx.loop_guard_status = status  # type: ignore[attr-defined]
    except Exception:
        pass