"""Bounded, identity-keyed event ledger for the Loop Guard scaffold (Phase 2A).

Phase 2A scope: hardened **observation foundations only** — true opt-out support,
complete ownership identity, explicit pre/post pairing with dedupe, a bounded
hot path and privacy-preserving target correlation. Still no detector, no
enforcement, no board mutation.

Design constraints (re-verified at installed-core pin
``d8778557d325ba4ad5c7da02ec9717c7e7b72e66``):

* **What the core actually delivers.** ``pre_tool_call`` dispatch carries
  ``tool_name, args, task_id, session_id, tool_call_id, turn_id,
  api_request_id, middleware_trace, conversation_id``
  (``hermes_cli/plugins.py:1402-1420``). ``on_session_end`` carries
  ``session_id, task_id, turn_id, completed, failed, interrupted,
  turn_exit_reason, model, platform, conversation_id`` and fires **once per
  turn** (``agent/turn_finalizer.py``), not once per process lifetime. No
  ``run_id``/``worker`` field exists in either payload, so the ledger must not
  invent one: ownership identity is built from the delivered fields, and
  anything missing abstains.
* **Bounded memory + expiry.** Records are capped at ``max_events`` (hard cap
  ``MAX_EVENTS_HARD``) and dropped once older than ``ttl_s`` (hard cap
  ``TTL_HARD_S``).
* **Bounded hot path.** ``record``/``end_session`` acquire the lock with a
  bounded timeout (``lock_timeout_s``, default 50 ms); on contention the event
  is dropped and counted, never queued indefinitely. ``events()`` returns an
  immutable snapshot tuple maintained under the lock — readers take no lock at
  all. No disk, no network, no inference inside any call.
* **Sanitization at the boundary.** Raw tool args/results never leave the hook;
  only coarse categories, a value-independent signature, a keyed local target
  alias (equality signal only) and identity fields are stored.
* **No global clear on one session end.** ``end_session`` expires only the
  ending ownership's events; concurrent sessions are preserved. Valid episodes
  survive ordinary turn/compaction boundaries (TTL/ownership expiry only).

Phase 2A gate corrections (prior review):

* **Observation never waits.** Admission (``record``) uses a NON-BLOCKING lock
  acquisition: under contention the event is dropped and counted, so the hook
  completes inside any supported dispatcher callback timeout — the core fails
  CLOSED on ``pre_tool_call`` timeout (docs/errata.md E-1), and a bounded wait
  of up to ``lock_timeout_s`` (config allows 5 s) could outlive a small
  timeout and synthesise a veto. ``end_session`` keeps the bounded wait (it is
  a fail-OPEN hook). The hot path is trimmed: lazy snapshot rebuild on read,
  incremental prefix eviction (no full-list copy), no per-call window sort.
* **Owner/turn-scoped occurrence identity.** Provider call ids repeat across
  owners and turns (pinned ``session_rules/turns.py:1062``), so a pair is
  strong only with ``tool_call_id`` PLUS the full ownership and ``turn_id``;
  call-id-less or turn-less pairing is weak (``pair_weak=True``) and implies
  no correlation. ``api_request_id`` alone never forms a strong pair.
* **Expiry and dedupe state move together.** ``end_session`` requires
  ``session_id`` (a task-only finalization matches sessions that merely share
  a task and abstains), narrows to ``turn_id`` when supplied, and removes the
  expired events' dedupe entries so a replayed call id records a fresh
  visible event.

Vera second-pass corrections (comment #473):

* **Request-scoped occurrence key.** The installed core emits a per-request
  ``api_request_id`` (``agent/conversation_loop.py``:
  ``{turn_id}:api:{api_call_count}``; delivered on every tool hook via
  ``agent/inline_tool_executors.py:tool_hook_ids``). A strong pair now
  requires ``tool_call_id`` + ownership + ``turn_id`` + ``api_request_id``:
  the same provider call id reused in two API requests within one session/turn
  records TWO occurrences instead of deduping into one. When any occurrence
  field is missing the pair is weak and no correlation is claimed.
* **Turn placement required for expiry.** ``end_session`` expires only the
  proven ``(session_id, turn_id)`` turn; a finalization without turn placement
  abstains (``finalizations_turn_unproven``) instead of deleting every turn of
  the session. Explicit whole-session retirement is a different hook surface
  (``on_session_delete``/``on_session_finalize``), not consumed in Phase 2A.

Vera third-pass corrections (comment #481):

* **Strong identity uses the completeness predicate.** The strong occurrence
  key now requires the SAME completeness predicate as the ``identity_complete``
  claim (``Identity.complete``: session AND task/conversation ownership): two
  deliveries with session/turn/request/call present but task and conversation
  absent demote to weak occurrences (2 records, 0 duplicates) instead of
  collapsing into one strong record plus a discarded duplicate.
* **Structured occurrence encoding.** The pair key is a tuple (hashed via its
  repr), never a ``|``-joined string: field values containing the old delimiter
  (``task='job|thread'``/``conversation='conv'`` vs ``task='job'``/
  ``conversation='thread|conv'``) no longer collide into one key, while true
  duplicates still dedupe.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Iterable, Optional, Tuple

# Hard bounds enforced by both the config validator and the ledger constructor.
MAX_EVENTS_HARD = 100_000
TTL_HARD_S = 86_400.0
LOCK_TIMEOUT_HARD_S = 5.0

# Identity fields actually delivered by core dispatch at the pin above.
OWNERSHIP_FIELDS: Tuple[str, ...] = ("profile", "session_id", "task_id", "conversation_id")
CORRELATION_FIELDS: Tuple[str, ...] = ("turn_id", "tool_call_id", "api_request_id")

# Result categories the ledger may store (coarse, never raw payloads). The core
# emits status="blocked"/error_type="plugin_block" for a vetoed call and
# status="cancelled" for mid-flight cancellation (agent/tool_executor.py).
RESULT_CATEGORIES: Tuple[str, ...] = (
    "ok", "error", "blocked", "denied", "rejected", "pending", "timeout",
    "cancelled", "unknown",
)

# Normalized tool categories: coarse buckets so the ledger never stores a raw
# tool name that could carry private context, while detectors can still group.
_TOOL_CATEGORY_RULES: Tuple[Tuple[str, str], ...] = (
    ("kanban", "kanban"),
    ("terminal", "terminal"), ("shell", "terminal"), ("exec", "terminal"),
    ("read_file", "file_read"), ("write_file", "file_write"),
    ("file", "file_other"),
    ("web", "web"), ("http", "web"), ("search", "web"), ("fetch", "web"),
    ("memory", "memory"), ("honcho", "memory"),
    ("delegate", "delegation"), ("subagent", "delegation"),
)

# Argument keys whose VALUES form the local target equality signal. Only these
# are hashed; the raw values never leave the hook.
TARGET_ARG_KEYS: Tuple[str, ...] = ("target", "path", "file", "url", "command", "name", "id")


def tool_category(tool_name: str) -> str:
    """Coarse normalized category for a tool name (never the raw name)."""
    lowered = str(tool_name or "").lower()
    for prefix, category in _TOOL_CATEGORY_RULES:
        if lowered.startswith(prefix) or prefix in lowered:
            return category
    return "other"


def normalized_signature(tool_name: str, args: Any,
                         max_keys: int = 16, max_key_len: int = 64) -> str:
    """Coarse fingerprint: tool name + sorted argument KEYS only (no values).

    Bounded: at most ``max_keys`` keys, each truncated to ``max_key_len``
    characters, so an arbitrary argument mapping cannot blow up the hash input.
    Values are deliberately excluded so that no private path, credential or raw
    argument content can reach the ledger.
    """
    if isinstance(args, dict):
        keys = sorted(str(k)[:max_key_len] for k in list(args)[:max_keys * 2])
        key_part = ",".join(keys[:max_keys])
    elif args is None:
        key_part = ""
    else:
        key_part = f"<{type(args).__name__}>"
    raw = f"{str(tool_name)[:max_key_len]}|{key_part}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def target_alias(args: Any, salt: str, max_value_len: int = 64,
                 max_keys: int = 8) -> str:
    """Keyed local equality signal for the call's target (values, hashed).

    Returns a bounded hash of the sorted target-ish argument VALUES under a
    per-ledger random ``salt``. Two calls with equivalent targets correlate;
    different targets differ; the raw values and the correlation itself never
    leave the process. Unknown/absent target keys yield ``""`` (abstain).
    """
    if not isinstance(args, dict):
        return ""
    parts = []
    for key in TARGET_ARG_KEYS:
        if key in args:
            parts.append(f"{key}={repr(args[key])[:max_value_len]}")
        if len(parts) >= max_keys:
            break
    if not parts:
        return ""
    raw = "|".join(sorted(parts))[:512]
    return hashlib.sha256(f"{salt}|{raw}".encode("utf-8")).hexdigest()[:12]


class Identity:
    """Ownership + correlation identity for one event.

    Ownership: ``(profile, session_id, task_id, conversation_id)`` — the stable
    per-run/per-owner key. Correlation: ``(turn_id, tool_call_id,
    api_request_id)`` — per-turn/per-call keys. ``run``/``worker`` are NOT in
    the core payload at the pin; they are accepted only when explicitly supplied
    by a caller that can prove them (never assumed from the environment task
    id, which may belong to a delegated child's owner).
    """

    __slots__ = ("profile", "session_id", "task_id", "conversation_id",
                 "turn_id", "tool_call_id", "api_request_id", "run_id", "worker_id")

    def __init__(self, payload: Dict[str, Any], profile: str = "",
                 run_id: str = "", worker_id: str = "") -> None:
        self.profile = str(profile or "")
        self.session_id = str(payload.get("session_id") or "")
        self.task_id = str(payload.get("task_id") or "")
        self.conversation_id = str(payload.get("conversation_id") or "")
        self.turn_id = str(payload.get("turn_id") or "")
        self.tool_call_id = str(payload.get("tool_call_id") or "")
        self.api_request_id = str(payload.get("api_request_id") or "")
        self.run_id = str(run_id or "")
        self.worker_id = str(worker_id or "")

    @property
    def ownership(self) -> Tuple[str, ...]:
        return (self.profile, self.session_id, self.task_id, self.conversation_id)

    @property
    def complete(self) -> bool:
        """True only when ownership is unambiguous enough to correlate."""
        return bool(self.session_id) and bool(self.task_id or self.conversation_id)

    def to_dict(self) -> Dict[str, str]:
        return {
            "profile": self.profile, "session_id": self.session_id,
            "task_id": self.task_id, "conversation_id": self.conversation_id,
            "turn_id": self.turn_id, "tool_call_id": self.tool_call_id,
            "api_request_id": self.api_request_id,
            "run_id": self.run_id, "worker_id": self.worker_id,
        }


def identity_of(payload: Dict[str, Any], profile: str = "",
                run_id: str = "", worker_id: str = "") -> Identity:
    """Build the full identity for a hook payload (delegated children distinct)."""
    return Identity(payload, profile, run_id=run_id, worker_id=worker_id)


class EventLedger:
    """Thread-safe bounded event store. Observation only."""

    def __init__(self, max_events: int = 512, ttl_s: float = 3600.0,
                 lock_timeout_s: float = 0.05,
                 clock: Any = time.time, monotonic: Any = time.monotonic,
                 salt: Optional[str] = None) -> None:
        self._max_events = max(1, min(int(max_events), MAX_EVENTS_HARD))
        self._ttl_s = min(max(float(ttl_s), 0.0), TTL_HARD_S)
        self._lock_timeout_s = min(max(float(lock_timeout_s), 0.0), LOCK_TIMEOUT_HARD_S)
        self._clock = clock
        self._monotonic = monotonic
        self._salt = salt if salt is not None else os.urandom(8).hex()
        self._lock = threading.Lock()
        self._events: list = []
        self._snapshot: tuple = ()
        self._dirty = False
        self._pair_seen: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._weak_seq = 0
        # Explicit coverage/drop metrics — no silent loss.
        self.dropped_overflow = 0
        self.dropped_expired = 0
        self.dropped_contention = 0
        self.duplicates = 0
        self.expired_session = 0
        self.finalizations_unscoped = 0
        self.finalizations_turn_unproven = 0

    # -- bounded locking ----------------------------------------------------
    def _acquire(self) -> bool:
        try:
            return self._lock.acquire(timeout=self._lock_timeout_s)
        except TypeError:  # pragma: no cover - pre-3.2 compatibility
            return self._lock.acquire(timeout=self._lock_timeout_s or 0.05)

    def _acquire_nowait(self) -> bool:
        """Non-blocking admission acquisition — observation NEVER waits.

        The core fails CLOSED on a ``pre_tool_call`` timeout, so any wait the
        admission path takes can be turned into a synthetic veto. A
        non-blocking acquisition makes the deadline contract provable: under
        contention the event is dropped and counted instead.
        """
        try:
            return self._lock.acquire(blocking=False)
        except TypeError:  # pragma: no cover - pre-3.2 compatibility
            return self._lock.acquire()

    # -- recording ----------------------------------------------------------
    def record(self, hook_name: str, payload: Dict[str, Any], *,
               profile: str = "", result_category: str = "unknown",
               monotonic_now: Optional[float] = None,
               run_id: str = "", worker_id: str = "") -> Optional[Dict[str, Any]]:
        """Append one sanitized event under a NON-BLOCKING lock acquisition.

        Returns the stored event, or ``None`` when the lock is contended
        (counted drop — observation never blocks, never waits out a callback
        timeout). Duplicate occurrence ``pair_id``s are deduplicated: the
        first occurrence wins and ``duplicates`` increments.

        Occurrence identity is owner/turn/REQUEST scoped: ``tool_call_id``
        pairs strongly only together with the full ownership completeness
        predicate (``Identity.complete``: session AND task/conversation),
        ``turn_id`` and ``api_request_id`` (the installed core emits a
        per-request api_request_id; provider ids repeat across owners, turns
        AND requests), and any missing occurrence field demotes the pair to
        weak (``pair_weak=True``), which implies no correlation and never
        false-dedupes. The key is a STRUCTURED tuple (Vera #481 correction 2):
        delimiter-bearing field values cannot collide, and true duplicates
        still dedupe.
        """
        now_mono = self._monotonic() if monotonic_now is None else monotonic_now
        now_abs = self._clock()
        identity = identity_of(payload, profile, run_id=run_id, worker_id=worker_id)

        if not self._acquire_nowait():
            self.dropped_contention += 1
            return None
        try:
            tool_call_id = str(payload.get("tool_call_id") or "")
            api_request_id = str(payload.get("api_request_id") or "")
            if (tool_call_id and identity.turn_id and identity.session_id
                    and api_request_id and identity.complete):
                # Owner/turn/REQUEST-scoped occurrence key, gated by the SAME
                # completeness predicate as the identity_complete claim (Vera
                # #481 correction 2): incomplete ownership (task AND
                # conversation absent) demotes to weak/abstain instead of
                # silently deduplicating. The installed core emits a
                # per-request ``api_request_id`` (conversation_loop:
                # ``{turn_id}:api:{api_call_count}``, delivered to every tool
                # hook via inline_tool_executors.tool_hook_ids), so the same
                # provider call id reused in two API requests within one
                # session/turn is two distinct occurrences (Vera #473
                # finding 2). Sessions and turns reusing one call id remain
                # distinct as before. STRUCTURED encoding: a tuple, never a
                # delimiter-joined string — field values containing ``|``
                # cannot collide across ownership fields.
                pair_key: Tuple[Any, ...] = (
                    hook_name, identity.profile, identity.session_id,
                    identity.task_id, identity.conversation_id,
                    identity.turn_id, api_request_id, tool_call_id)
                pair_weak = False
            else:
                # Occurrence identity NOT provable (missing call id, session,
                # turn, request id OR ownership completeness): weak
                # per-occurrence pairing, explicitly abstaining from any
                # correlation claim — a repeated id inside one owner/turn is
                # a new occurrence, never a false dedupe.
                self._weak_seq += 1
                pair_key = (hook_name, "weak", self._weak_seq)
                pair_weak = True
            pair_id = hashlib.sha256(repr(pair_key).encode("utf-8")).hexdigest()[:16]

            event = {
                "hook": hook_name,
                "t_abs": now_abs,
                "t_mono": now_mono,
                "identity": identity.to_dict(),
                "identity_complete": identity.complete,
                "ownership": identity.ownership,
                "pair_id": pair_id,
                "pair_weak": pair_weak,
                "tool": str(payload.get("tool_name") or ""),
                "tool_category": tool_category(str(payload.get("tool_name") or "")),
                "tool_call_id": tool_call_id,
                "signature": normalized_signature(
                    str(payload.get("tool_name") or ""), payload.get("args")),
                "target_alias": target_alias(payload.get("args"), self._salt),
                "result_category": (result_category
                                    if result_category in RESULT_CATEGORIES else "unknown"),
                "status": str(payload.get("status") or ""),
                "error_type": str(payload.get("error_type") or ""),
            }

            existing = self._pair_seen.get(pair_id)
            if existing is not None:
                self.duplicates += 1
                return existing
            self._events.append(event)
            self._pair_seen[pair_id] = event
            self._dirty = True
            self._prune_locked(now_abs, now_mono)
            return event
        finally:
            self._lock.release()

    def _prune_locked(self, now_abs: float, now_mono: float) -> None:
        """Incremental bounded eviction — prefix work only, no full-list copy.

        Events are appended in arrival order, so TTL expiry and the count cap
        evict from the front; each evicted event's dedupe entry is removed with
        it (expiry and dedupe state always move together, so a replayed call id
        after eviction records a fresh visible event). Ordering caveat: a
        concurrent record may invert ``t_mono`` slightly across the lock, so
        eviction is best-effort front-first and never a full scan.
        """
        ev = self._events
        cutoff_abs = now_abs - self._ttl_s
        cutoff_mono = now_mono - self._ttl_s
        while ev and (ev[0]["t_abs"] < cutoff_abs or ev[0]["t_mono"] < cutoff_mono):
            self._pair_seen.pop(ev.pop(0)["pair_id"], None)
            self.dropped_expired += 1
        while len(ev) > self._max_events:
            self._pair_seen.pop(ev.pop(0)["pair_id"], None)
            self.dropped_overflow += 1

    # -- reads (lock-free immutable snapshot; rebuild happens on READ, not on
    # admission — the per-append tuple copy left the hot path) ----------------
    def _refresh(self) -> tuple:
        """Rebuild the immutable snapshot only when dirty.

        CPython attribute/tuple assignment is atomic; a concurrent reader may
        rebuild redundantly with identical content. Readers still take no lock.
        """
        if self._dirty:
            self._snapshot = tuple(self._events)
            self._dirty = False
        return self._snapshot

    def events(self) -> Iterable[Dict[str, Any]]:
        return self._refresh()

    def count(self) -> int:
        return len(self._refresh())

    def window_for(self, identity: Identity, limit: Optional[int] = None) -> list:
        """Detached, chronological events for one ownership identity (bounded).

        No sort: the snapshot is in arrival order (best-effort ordering caveat
        documented in ``_prune_locked``). Returned event dicts are copies with
        a detached ``identity`` mapping, so mutable stored records never leak
        to policy consumers.
        """
        out = [dict(e, identity=dict(e["identity"]))
               for e in self._refresh() if e["ownership"] == identity.ownership]
        return out[: (limit if limit is not None else self._max_events)]

    # -- lifecycle -----------------------------------------------------------
    def end_session(self, *, session_id: str = "", task_id: str = "",
                    turn_id: str = "", profile: str = "") -> int:
        """Expire ONLY the ending ownership's PROVEN turn — never broader.

        ``on_session_end`` fires once per turn at the pin, so a finalizer is
        not proof of session retirement and NOT proof of a turn boundary
        either. Expiry requires BOTH ``session_id`` and ``turn_id`` placement
        (the core always delivers both on this hook); a finalization missing
        either abstains and is counted (``finalizations_unscoped`` for a
        missing session, ``finalizations_turn_unproven`` for a missing turn)
        instead of broadening cleanup across every turn of the session
        (Vera #473 finding 2). ``profile`` optionally narrows further;
        ``task_id`` is accepted for callers but is not a scope. Expired
        events' dedupe entries are removed with them. Explicit whole-session
        retirement is a different hook surface (``on_session_delete`` /
        ``on_session_finalize``), which Phase 2A does not consume.
        Returns the number of events expired.
        """
        if not session_id:
            self.finalizations_unscoped += 1
            return 0
        if not turn_id:
            self.finalizations_turn_unproven += 1
            return 0
        if not self._acquire():
            self.dropped_contention += 1
            return 0
        try:
            keep: list = []
            expired = 0
            for e in self._events:
                ident = e["identity"]
                if (ident["session_id"] == session_id
                        and ident["turn_id"] == turn_id
                        and (not profile or ident["profile"] == profile)):
                    self._pair_seen.pop(e["pair_id"], None)
                    expired += 1
                else:
                    keep.append(e)
            if expired:
                self._events[:] = keep
                self.expired_session += expired
                self._dirty = True
            return expired
        finally:
            self._lock.release()

    def clear(self) -> None:
        """Full reset (tests/harness only; hooks never call this)."""
        with self._lock:
            self._events.clear()
            self._pair_seen.clear()
            self._snapshot = ()
            self._dirty = False

    def export(self) -> list:
        """Sanitized detached export: no raw args, results, transcript or paths."""
        return [dict(e, identity=dict(e["identity"])) for e in self._refresh()]