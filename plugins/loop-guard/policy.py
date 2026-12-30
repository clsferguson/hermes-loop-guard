"""Policy interface scaffold — NO detector, NO enforcement in Phase 2A.

The detector is deliberately out of scope for this phase. This module fixes the
*contract* a future detector must satisfy so the harness and baselines can be
built and measured against it now:

    decide(event_window, context) -> Optional[Directive]

where ``event_window`` is the ownership-keyed chronological event list from
:mod:`.ledger` and ``context`` carries at least:

* ``mode``: ``"observe"`` (Phase 2A) — advisory only, never a veto source yet;
* ``identity_complete``: ``False`` when session/task/conversation ids are
  missing or ambiguous — a future detector MUST abstain (return ``None``) in
  that case rather than hard-stop;
* ``enabled``: always ``True`` when ``decide`` is reached (disabled plugins do
  not observe at all).

``Directive`` is a Hermes ``pre_tool_call`` return value:
``{"action": "block"|"approve"|"modify", "message": str, ...}`` or ``None``.

Hard constraints recorded from the pinned core (docs/compatibility-matrix.md,
pin ``d8778557``):

* A ``pre_tool_call`` callback that **raises or times out fails CLOSED** — the
  tool is blocked with a synthetic directive. Every implementation must be
  exception-safe and bounded (no network, no disk I/O, no unbounded lock, no
  inference inside the callback). Exception masking does not cure a timeout.
* ``block`` outranks ``approve`` regardless of registration order; a ``block``
  without a message is ignored.
* A veto does **not** cancel the turn: the tool is skipped, the model sees
  ``{"error": message}`` and the loop continues. Only a native guardrail halt
  ends the turn. Do not claim "terminated" from a veto.
* Native approval rules are always authoritative; the guard must abstain
  (return ``None``) when identity/context is unknown rather than hard-stop.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

Directive = Dict[str, Any]


class Policy:
    """Interface a future detector implements. Base class = abstain.

    ``needs_window`` declares whether ``decide`` consumes the ownership event
    window. The observe hot path computes the window ONLY when this is True
    (a full-ledger scan per call), so a policy that abstains without looking
    — like :class:`NullPolicy` — leaves the default ``False`` and keeps
    admission O(1). A Phase 2B detector that needs the window MUST set
    ``needs_window = True`` and accept the scan cost.
    """

    name = "policy"
    needs_window = False

    def decide(self, window: List[Dict[str, Any]], context: Dict[str, Any]) -> Optional[Directive]:
        raise NotImplementedError


class NullPolicy(Policy):
    """Phase 2A default: never enforces. Used by the harness to prove the
    observe-only path is inert (no veto, no guidance, no board mutation)."""

    name = "null"
    needs_window = False  # abstains without consuming the window

    def decide(self, window: List[Dict[str, Any]], context: Dict[str, Any]) -> Optional[Directive]:
        return None