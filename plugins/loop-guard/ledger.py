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
* **Bounded memory + enforced age.** Records are capped at ``max_events``
  (hard cap ``MAX_EVENTS_HARD``) and dropped once older than ``ttl_s`` (hard
  cap ``TTL_HARD_S``). Age has an ENFORCEABLE read meaning (Vera #642-1):
  expired rows are invisible to every read (``events``/``count``/
  ``window_for``/``export``) immediately, independent of admission, and an
  expired row never wins dedupe.
* **Bounded hot path.** ``record`` acquires the lock NON-BLOCKING (under
  contention the event is dropped and counted); ``end_session``/``clear`` use
  the bounded ``lock_timeout_s`` wait (a cleanup/finalizer deadline, NOT an
  admission deadline). Per-admission eviction work is bounded (Vera #642-2):
  TTL expiry evicts at most ``EVICTION_BATCH_S`` rows from the front per
  admission (``deque`` O(1) pops); the count cap evicts amortized O(1) per
  admission; every retained raw string field is bounded to ``FIELD_BOUND_S``.
* **Sanitization at the boundary.** Raw tool args/results never leave the hook.
  Two schemas (Vera #642-4): the STORED record is the local correlation schema
  (bounded raw identity for ownership matching and dedupe), and ``export``
  publishes an ALLOWLISTED reporting schema (coarse categories, opaque
  hashes; unknown status/error-type values map to ``"unknown"``, the raw tool
  name is dropped). The export is reporting-only and must not be reused as a
  provider payload without re-sanitization.
* **No global clear on one session end.** ``end_session`` expires only the
  ending ownership's events; concurrent sessions are preserved. Valid episodes
  survive ordinary turn/compaction boundaries (TTL/ownership expiry only). A
  proven retirement also fences LATE PLACED admissions for that turn through a
  bounded tombstone store (``RETIRED_MAX_S`` cap, TTL-expired on insert);
  weak/unplaced deliveries keep recording fresh (the #473 replay contract).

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

Vera baseline corrections (comment #642, findings 1-4 + config):

* **Read-enforced age, dedupe expiry and retirement fencing (#642-1).**
  Expired rows are hidden on every read and cannot win dedupe; a proven turn
  retirement fences late placed admissions through bounded tombstones.
* **Bounded ingestion (#642-2).** ``deque`` storage, a per-admission eviction
  budget, lazy argument-key extraction, bounded raw fields, and an exact vs
  approx target-alias class (prefix collisions are marked, never silently
  equal).
* **Occurrence/stage separation and consistent snapshots (#642-3).** The
  occurrence key excludes the hook name (``occurrence_id`` is stage
  independent and joinable via ``stages_for``); ``pair_id`` stays the
  stage-scoped dedupe key. Snapshot publication re-checks the dirty flag so a
  writer's invalidation is never lost; reads return detached copies.
* **Allowlisted export schema (#642-4).** See the design constraints above.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict, deque
from itertools import islice
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Hard bounds enforced by both the config validator and the ledger constructor.
MAX_EVENTS_HARD = 100_000
TTL_HARD_S = 86_400.0
LOCK_TIMEOUT_HARD_S = 5.0

# Vera #642 bounded-ingestion bounds.
FIELD_BOUND_S = 64        # every retained raw string field is truncated here
EVICTION_BATCH_S = 512    # max TTL rows evicted per admission (bounded work)
RETIRED_MAX_S = 64        # bounded retirement-tombstone store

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

# Allowlisted categories for the exported status/error-type fields (#642-4):
# an unknown value maps to "unknown" and is never echoed verbatim.
ERROR_TYPE_CATEGORIES: Tuple[str, ...] = (
    "plugin_block", "timeout", "cancelled", "tool_error", "unknown",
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


def _bounded_text(value: Any, limit: int = FIELD_BOUND_S) -> str:
    """Bounded raw string field: never store/echo more than ``limit`` chars."""
    return str(value or "")[:limit]


def _hash_key(obj: Any) -> str:
    return hashlib.sha256(repr(obj).encode("utf-8")).hexdigest()[:16]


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

    Bounded (Vera #642-2): at most ``max_keys`` keys, each truncated to
    ``max_key_len`` characters, extracted LAZILY (``islice``) so an arbitrary
    argument mapping cannot blow up the hash input or materialise the full key
    list. Values are deliberately excluded so that no private path, credential
    or raw argument content can reach the ledger.
    """
    if isinstance(args, dict):
        keys = sorted(str(k)[:max_key_len] for k in islice(args, max_keys * 2))
        key_part = ",".join(keys[:max_keys])
    elif args is None:
        key_part = ""
    else:
        key_part = f"<{type(args).__name__}>"
    raw = f"{str(tool_name)[:max_key_len]}|{key_part}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def target_alias_with_info(args: Any, salt: str, max_value_len: int = 64,
                           max_keys: int = 8) -> Tuple[str, Dict[str, Any]]:
    """Keyed local equality signal for the call's target (values, hashed).

    Returns ``(alias, info)`` where ``info`` marks the equivalence class
    (Vera #642-2):

    * exact class (every target value within ``max_value_len``): the alias
      hashes the FULL value, so equality is evidence of target equivalence;
    * approx class (any value exceeds the bound): the alias hashes a bounded
      length+prefix+suffix digest, so equality is NOT evidence of equivalence
      and consumers must read ``approx`` (a huge value's own ``repr`` is still
      materialised in full — a documented limit).

    Unknown/absent target keys yield ``""`` (abstain).
    """
    if not isinstance(args, dict):
        return "", {"approx": False, "exact_keys": 0}
    parts: List[str] = []
    approx = False
    exact_keys = 0
    for key in TARGET_ARG_KEYS:
        if key not in args:
            continue
        value = args[key]
        if isinstance(value, str):
            if len(value) > max_value_len:
                approx = True
                parts.append(f"{key}=L{len(value)}:"
                             f"{value[:max_value_len]}:{value[-max_value_len:]}")
            else:
                parts.append(f"{key}={value}")
                exact_keys += 1
        else:
            text = repr(value)
            if len(text) > max_value_len:
                approx = True
                parts.append(f"{key}=R{len(text)}:{text[:max_value_len]}")
            else:
                parts.append(f"{key}={text}")
                exact_keys += 1
        if len(parts) >= max_keys:
            break
    if not parts:
        return "", {"approx": False, "exact_keys": 0}
    raw = "|".join(sorted(parts))[:512]
    return (hashlib.sha256(f"{salt}|{raw}".encode("utf-8")).hexdigest()[:12],
            {"approx": approx, "exact_keys": exact_keys})


def target_alias(args: Any, salt: str, max_value_len: int = 64,
                 max_keys: int = 8) -> str:
    """Back-compatible alias-only view of :func:`target_alias_with_info`."""
    alias, _ = target_alias_with_info(args, salt, max_value_len, max_keys)
    return alias


class Identity:
    """Ownership + correlation identity for one event.

    Ownership: ``(profile, session_id, task_id, conversation_id)`` — the stable
    per-run/per-owner key. Correlation: ``(turn_id, tool_call_id,
    api_request_id)`` — per-turn/per-call keys. ``run``/``worker`` are NOT in
    the core payload at the pin; they are accepted only when explicitly supplied
    by a caller that can prove them (never assumed from the environment task
    id, which may belong to a delegated child's owner). Every retained field is
    bounded to ``FIELD_BOUND_S`` (Vera #642-2); two owners differing only past
    the bound collapse to one alias and are documented as a limitation.
    """

    __slots__ = ("profile", "session_id", "task_id", "conversation_id",
                 "turn_id", "tool_call_id", "api_request_id", "run_id", "worker_id")

    def __init__(self, payload: Dict[str, Any], profile: str = "",
                 run_id: str = "", worker_id: str = "") -> None:
        self.profile = _bounded_text(profile)
        self.session_id = _bounded_text(payload.get("session_id"))
        self.task_id = _bounded_text(payload.get("task_id"))
        self.conversation_id = _bounded_text(payload.get("conversation_id"))
        self.turn_id = _bounded_text(payload.get("turn_id"))
        self.tool_call_id = _bounded_text(payload.get("tool_call_id"))
        self.api_request_id = _bounded_text(payload.get("api_request_id"))
        self.run_id = _bounded_text(run_id)
        self.worker_id = _bounded_text(worker_id)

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


def _detach(event: Dict[str, Any]) -> Dict[str, Any]:
    """Detached copy: mutating a returned record never touches stored state."""
    return dict(event, identity=dict(event["identity"]))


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
        self._events: deque = deque()
        self._snapshot: tuple = ()
        self._dirty = False
        self._pair_seen: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._weak_seq = 0
        # Bounded retirement tombstones (#642-1): (profile|"" , session, turn)
        # -> insertion time. Capped at RETIRED_MAX_S, TTL-expired on insert.
        self._retired: "OrderedDict[Tuple[str, str, str], float]" = OrderedDict()
        # Explicit coverage/drop metrics — no silent loss.
        self.dropped_overflow = 0
        self.dropped_expired = 0
        self.dropped_contention = 0
        self.dropped_retired = 0
        self.duplicates = 0
        self.expired_session = 0
        self.finalizations_unscoped = 0
        self.finalizations_turn_unproven = 0

    # -- bounded locking ----------------------------------------------------
    def _acquire(self) -> bool:
        """Bounded wait — cleanup/finalizer paths only, never admission."""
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

    # -- expiry helpers -------------------------------------------------------
    def _is_expired(self, event: Dict[str, Any], now_abs: float,
                    now_mono: float) -> bool:
        return (event["t_abs"] < now_abs - self._ttl_s
                or event["t_mono"] < now_mono - self._ttl_s)

    def _visible(self) -> List[Dict[str, Any]]:
        """Read-enforced age (#642-1): snapshot rows minus everything expired
        at the current clock, independent of any admission."""
        snap = self._refresh()
        now_abs = self._clock()
        now_mono = self._monotonic()
        cutoff_abs = now_abs - self._ttl_s
        cutoff_mono = now_mono - self._ttl_s
        return [e for e in snap
                if not (e["t_abs"] < cutoff_abs or e["t_mono"] < cutoff_mono)]

    # -- recording ----------------------------------------------------------
    def record(self, hook_name: str, payload: Dict[str, Any], *,
               profile: str = "", result_category: str = "unknown",
               monotonic_now: Optional[float] = None,
               run_id: str = "", worker_id: str = "") -> Optional[Dict[str, Any]]:
        """Append one sanitized event under a NON-BLOCKING lock acquisition.

        Returns the stored event, or ``None`` when the lock is contended or a
        placed late admission hits a retired turn (both counted drops).
        Duplicate occurrence ``pair_id``s are deduplicated: the first LIVE
        occurrence wins and ``duplicates`` increments; an EXPIRED occurrence
        never wins dedupe (#642-1).

        Occurrence identity is owner/turn/REQUEST scoped and STAGE
        INDEPENDENT (#642-3): ``occurrence_id`` joins the pre/post deliveries
        of one fully placed call, while ``pair_id`` remains the stage-scoped
        dedupe key. A strong pair requires ``tool_call_id`` + the full
        ownership completeness predicate (``Identity.complete``) + ``turn_id``
        + ``api_request_id``; anything missing demotes to weak
        (``pair_weak=True``), which claims no correlation and never
        false-dedupes. Keys are STRUCTURED tuples, never delimiter strings.
        """
        now_mono = self._monotonic() if monotonic_now is None else monotonic_now
        now_abs = self._clock()
        identity = identity_of(payload, profile, run_id=run_id, worker_id=worker_id)

        if not self._acquire_nowait():
            self.dropped_contention += 1
            return None
        try:
            hook = _bounded_text(hook_name)
            tool_call_id = _bounded_text(payload.get("tool_call_id"))
            api_request_id = _bounded_text(payload.get("api_request_id"))
            if (tool_call_id and identity.turn_id and identity.session_id
                    and api_request_id and identity.complete):
                # Owner/turn/REQUEST-scoped occurrence key, gated by the SAME
                # completeness predicate as the identity_complete claim (#481-2).
                # The hook name is EXCLUDED from the occurrence key so the
                # pre/post deliveries of one call share one occurrence_id
                # (#642-3); the stage-scoped pair key keeps per-stage dedupe.
                # STRUCTURED encoding: tuples, never delimiter-joined strings.
                occurrence_key: Tuple[Any, ...] = (
                    identity.profile, identity.session_id,
                    identity.task_id, identity.conversation_id,
                    identity.turn_id, api_request_id, tool_call_id)
                pair_key: Tuple[Any, ...] = (hook, occurrence_key)
                pair_weak = False
            else:
                # Occurrence identity NOT provable (missing call id, session,
                # turn, request id OR ownership completeness): weak
                # per-delivery pairing, explicitly abstaining from any
                # correlation claim — a repeated id inside one owner/turn is
                # a new occurrence, never a false dedupe.
                self._weak_seq += 1
                occurrence_key = ("weak", self._weak_seq)
                pair_key = (hook, occurrence_key)
                pair_weak = True
            occurrence_id = _hash_key(("occ", occurrence_key))
            pair_id = _hash_key(pair_key)

            # Retirement fencing (#642-1): a placed late admission for an
            # already-retired turn does not undo the retirement. Bounded
            # tombstone store; weak/unplaced deliveries are never fenced.
            if not pair_weak and self._is_retired(identity):
                self.dropped_retired += 1
                return None

            alias, alias_info = target_alias_with_info(payload.get("args"),
                                                       self._salt)
            event = {
                "hook": hook,
                "t_abs": now_abs,
                "t_mono": now_mono,
                "identity": identity.to_dict(),
                "identity_complete": identity.complete,
                "ownership": identity.ownership,
                "occurrence_id": occurrence_id,
                "pair_id": pair_id,
                "pair_weak": pair_weak,
                "tool": _bounded_text(payload.get("tool_name")),
                "tool_category": tool_category(str(payload.get("tool_name") or "")),
                "tool_call_id": tool_call_id,
                "signature": normalized_signature(
                    str(payload.get("tool_name") or ""), payload.get("args")),
                "target_alias": alias,
                "target_alias_approx": alias_info["approx"],
                "result_category": (result_category
                                    if result_category in RESULT_CATEGORIES else "unknown"),
                "status": _bounded_text(payload.get("status")),
                "error_type": _bounded_text(payload.get("error_type")),
            }

            existing = self._pair_seen.get(pair_id)
            if existing is not None:
                if not self._is_expired(existing, now_abs, now_mono):
                    self.duplicates += 1
                    return existing
                # An expired row never wins dedupe (#642-1): drop the stale
                # entry and record a fresh occurrence.
                self._pair_seen.pop(pair_id, None)
            self._events.append(event)
            self._pair_seen[pair_id] = event
            self._dirty = True
            self._prune_locked(now_abs, now_mono)
            return event
        finally:
            self._lock.release()

    def _is_retired(self, identity: Identity) -> bool:
        """True when a proven retirement covers this identity's turn."""
        if not identity.session_id or not identity.turn_id:
            return False
        return ((identity.profile, identity.session_id, identity.turn_id)
                in self._retired
                or ("", identity.session_id, identity.turn_id) in self._retired)

    def _prune_locked(self, now_abs: float, now_mono: float) -> None:
        """Bounded incremental eviction — prefix work only (#642-2).

        Events are appended in arrival order, so TTL expiry and the count cap
        evict from the front via O(1) ``deque`` pops. TTL expiry is capped at
        ``EVICTION_BATCH_S`` rows per admission (remaining expired rows stay
        invisible on read and drain over later admissions); overflow eviction
        is amortized O(1) because admission appends one row. Each evicted
        event's dedupe entry is removed with it (expiry and dedupe state move
        together, so a replayed call id after eviction records a fresh visible
        event). Ordering caveat: a concurrent record may invert ``t_mono``
        slightly across the lock, so eviction is best-effort front-first and
        never a full scan.
        """
        ev = self._events
        cutoff_abs = now_abs - self._ttl_s
        cutoff_mono = now_mono - self._ttl_s
        budget = EVICTION_BATCH_S
        while (ev and budget > 0
               and (ev[0]["t_abs"] < cutoff_abs or ev[0]["t_mono"] < cutoff_mono)):
            self._pair_seen.pop(ev.popleft()["pair_id"], None)
            self.dropped_expired += 1
            budget -= 1
        while len(ev) > self._max_events:
            self._pair_seen.pop(ev.popleft()["pair_id"], None)
            self.dropped_overflow += 1

    # -- reads (lock-free snapshot; rebuild happens on READ, not on admission)
    def _refresh(self) -> tuple:
        """Rebuild the immutable snapshot only when dirty.

        Vera #642-3 consistency guard: the dirty flag is re-checked AFTER
        materialisation and cleared only when no writer re-dirtied the ledger
        during the build, so a writer's invalidation is never lost (a rebuild
        loop re-materialises until a clean build lands). CPython attribute/
        tuple assignment is atomic; a concurrent reader may rebuild redundantly
        with identical content. Readers take no lock.
        """
        while True:
            if not self._dirty:
                return self._snapshot
            self._dirty = False          # claim the invalidation
            snap = tuple(self._events)   # build
            if self._dirty:
                continue  # writer dirtied during the build: rebuild
            self._snapshot = snap
            return snap

    def events(self) -> Iterable[Dict[str, Any]]:
        """Detached, age-enforced snapshot view (never the stored dicts)."""
        return tuple(_detach(e) for e in self._visible())

    def count(self) -> int:
        return len(self._visible())

    def window_for(self, identity: Identity, limit: Optional[int] = None) -> list:
        """Detached, chronological events for one ownership identity (bounded).

        No sort: the snapshot is in arrival order (best-effort ordering caveat
        documented in ``_prune_locked``). Returned event dicts are copies with
        a detached ``identity`` mapping, so mutable stored records never leak
        to policy consumers.
        """
        out = [_detach(e) for e in self._visible()
               if e["ownership"] == identity.ownership]
        return out[: (limit if limit is not None else self._max_events)]

    def stages_for(self, occurrence_id: str) -> Dict[str, Dict[str, Any]]:
        """Join the stage deliveries of one STRONG occurrence (#642-3).

        Returns ``{hook_name: detached_event}`` for the visible non-weak
        events sharing ``occurrence_id`` (empty when the occurrence is unknown,
        weak or fully expired). Bounded by the visible row count.
        """
        out: Dict[str, Dict[str, Any]] = {}
        for e in self._visible():
            if e["occurrence_id"] == occurrence_id and not e["pair_weak"]:
                out[e["hook"]] = _detach(e)
        return out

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
        (#473-2). ``profile`` optionally narrows further; ``task_id`` is
        accepted for callers but is not a scope. Expired events' dedupe
        entries are removed with them. A bounded retirement tombstone is
        recorded so late PLACED admissions for the retired turn are fenced
        (#642-1); explicit whole-session retirement is a different hook
        surface (``on_session_delete``/``on_session_finalize``), which Phase
        2A does not consume. Returns the number of events expired.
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
            prof = _bounded_text(profile)
            keep: List[Dict[str, Any]] = []
            expired = 0
            for e in self._events:
                ident = e["identity"]
                if (ident["session_id"] == session_id
                        and ident["turn_id"] == turn_id
                        and (not prof or ident["profile"] == prof)):
                    self._pair_seen.pop(e["pair_id"], None)
                    expired += 1
                else:
                    keep.append(e)
            if expired:
                self._events.clear()
                self._events.extend(keep)
                self.expired_session += expired
                self._dirty = True
            self._retire_locked(prof, _bounded_text(session_id),
                                _bounded_text(turn_id), self._clock())
            return expired
        finally:
            self._lock.release()

    def _retire_locked(self, profile: str, session_id: str, turn_id: str,
                       now_abs: float) -> None:
        """Record a bounded retirement tombstone (cap + TTL expiry)."""
        cutoff = now_abs - self._ttl_s
        for key in [k for k, ts in self._retired.items() if ts < cutoff]:
            self._retired.pop(key, None)
        key = (profile, session_id, turn_id)
        self._retired.pop(key, None)
        self._retired[key] = now_abs
        while len(self._retired) > RETIRED_MAX_S:
            self._retired.popitem(last=False)

    def clear(self) -> None:
        """Full reset (tests/harness only; hooks never call this)."""
        with self._lock:
            self._events.clear()
            self._pair_seen.clear()
            self._retired.clear()
            self._snapshot = ()
            self._dirty = False

    def export(self) -> list:
        """Allowlisted reporting schema (#642-4), detached and age-enforced.

        No raw args, results, transcript, paths or raw tool name; unknown
        status/error-type values map to ``"unknown"``; identity is exposed as
        a bounded copy plus an opaque ``owner_alias``. Reporting only — not a
        provider payload without re-sanitization.
        """
        return [self._export_record(e) for e in self._visible()]

    def _export_record(self, e: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "hook": e["hook"],
            "t_abs": e["t_abs"],
            "t_mono": e["t_mono"],
            "tool_category": e["tool_category"],
            "result_category": e["result_category"],
            "status": (e["status"] if e["status"] in RESULT_CATEGORIES
                       else "unknown"),
            "error_type": (e["error_type"] if e["error_type"] in ERROR_TYPE_CATEGORIES
                           else "unknown"),
            "occurrence_id": e["occurrence_id"],
            "pair_id": e["pair_id"],
            "pair_weak": e["pair_weak"],
            "identity_complete": e["identity_complete"],
            "signature": e["signature"],
            "target_alias": e["target_alias"],
            "target_alias_approx": e["target_alias_approx"],
            "owner_alias": _hash_key(("owner", self._salt, e["ownership"]))[:12],
            "identity": dict(e["identity"]),
        }