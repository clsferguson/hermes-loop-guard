"""Reproducible comparative baselines over the blind synthetic fixture (Phase 2A).

Five baselines share one runner schema so later detector work is measured
against the same numbers:

| baseline | what it is | Phase 2A status |
|---|---|---|
| ``exact_signature`` | naive repeat detection on an identical (tool, target, args-variant) signature | reference (unchanged semantics) |
| ``native_guardrails`` | the **actual** installed ``agent.tool_guardrails.ToolCallGuardrailController`` replayed per ownership identity with the runtime's non-interactive effective config | corrected replay |
| ``candidate_deterministic`` | the future fault-episode ledger | interface stub (abstains) |
| ``model_only`` | decision-model-only scoring | interface stub over ``FakeProvider`` |
| ``hybrid`` | deterministic trigger + model scoring | trigger-gated: the provider is called ONLY for triggered episodes |

Corrections made in Phase 2A (coordinator review of the Phase 1 measurement):

* **Per-ownership controllers.** The Phase 1 harness ran ONE native controller
  for all identities; the runtime resets per turn within one agent session.
  Controllers are now keyed by ``(profile, session, run, worker)`` and reset on
  identity turn change ONLY (compaction boundaries are recorded, not reset;
  run boundaries start a fresh controller, matching ``agent_init``).
* **Veto sequencing.** ``after_call`` is called only for calls that actually
  ran: a ``before_call`` verdict that does not allow execution (steer/block/
  halt) skips it — matching ``agent/tool_executor.py`` ("Blocked calls never
  ran, so they are neither guardrail-observed …").
* **Effective config.** The controller is constructed with the installed
  defaults reproduced with ``hard_stop_enabled=True`` (non-interactive
  platforms), version-pinned in ``results["provenance"]`` together with the
  runtime file digest. Only code-relevant config fields are pinned.
* **Honest errors.** A broken baseline is recorded with its identity
  (``baseline``/``episode_id``) in ``results["errors"]``; the runner exits
  nonzero when any error occurred instead of masking it.
* **Metrics split.** FP/FN/abstain/latency are reported per baseline AND per
  split (calibration/holdout). The Phase 1 holdout is regression/dev only:
  its labels are visible in the tracked fixture, so it is not a blind holdout
  until Vera freezes a v3 blinded holdout.
* **Stub trigger gating.** ``hybrid`` makes the mock contractual trigger gate
  explicit: 0 provider calls absent suspicion, one bounded assessment per
  triggered episode. No periodic-only or normal-completion triggers by default.

Gate corrections (prior review) — replay is now
runtime-equivalent on boundary/coverage cases:

* **Reset at turn entry only.** The installed agent resets guardrails in
  ``turn_context._reset_per_turn_agent_state`` at TURN START; compaction does
  NOT reset (verified at pin ``d8778557``). A ``compaction`` boundary is
  recorded, never invented as a reset; a ``run`` boundary drops the controller
  (a new run is a new agent: ``agent_init`` constructs one per agent session).
* **Missing identity abstains.** Events without a provable session+turn
  placement cannot be attributed to a runtime controller, so they abstain
  instead of collapsing into one shared controller and triggering late.
* **Declared-source attestation.** ``_native_controller_class`` verifies the
  imported module resolves under the declared ``--hermes-src``; an
  already-imported module from another tree is a re-pin miss (loud error), not
  a silent reuse.
* **Explicit mappings honored; schema/label coverage validated.** An empty
  ``fixture``/``expected`` mapping evaluates exactly what was given (never the
  tracked default); every input episode must carry a label key entry with a
  known label and matching split, and input events must carry the schema keys
  and no oracle fields — violations raise instead of implying success.
* **Error denominators separate.** An errored baseline is attributed to its
  origin bucket under ``errors`` and is neither a miss nor clean proof.
* **Prefix-only hybrid submission.** When the gate triggers, the provider
  receives ONLY the events up to and including the trigger sequence — never
  the post-trigger completion.

Second-pass corrections (Vera comment #473):

* **Uncertain outcomes never fabricate success.** ``pending``/``unknown``/
  absent result categories are NOT proven completions: ``after_call`` is
  skipped for them (the installed controller's success path would otherwise
  clear the failure streak, ``agent/tool_guardrails.py``), the event is marked
  ``unresolved`` and counted. Coverage and unresolved counts are surfaced
  explicitly in the metrics buckets.
* **Unplaced episodes are uncovered, not missed.** An episode whose events all
  lacked provable placement abstains; its loop labels count under
  ``uncovered_loops`` instead of ``missed_loops`` — a coverage gap is not
  clean evidence of a miss.
* **Hybrid trigger must be locatable.** When the deterministic gate fires but
  the trigger sequence is missing or matches no input event, the provider is
  NOT called (``trigger_unlocated``, 0 provider calls) — no whole-episode
  window is submitted for an unlocatable trigger.

Third-pass corrections (Vera comment #481):

* **Attempted vs located+scored triggers.** ``run_hybrid`` locates the trigger
  sequence UNIQUELY in the inputs: absent (``trigger_unlocated``) or
  non-unique (``trigger_ambiguous`` — the old ``next()`` silently selected the
  first occurrence) placement abstains from trigger scoring as well as
  submission. The scored ``triggered`` flag is true ONLY for a uniquely located
  trigger, so an unlocatable trigger no longer records a false positive
  against a clean label; the attempt is reported separately in
  ``trigger_attempted``.
* **Unresolved-only coverage gaps are an observed-prefix metric, documented
  as such** (not claimed as complete evaluation): an episode whose outcomes are
  ALL unresolved still counts under ``missed_loops`` when it never triggered,
  with the ``unresolved_events`` denominator surfaced in the same bucket — the
  replay observed no proven completion, which is honest evidence of a miss on
  the observed prefix, not a full-evaluation verdict.

The historical Phase 1 numbers (not included in the public source)
remain preserved as historical evidence but are **invalid as a production
comparison**: they used one shared controller, called ``after_call`` after
vetoes and used default (interactive) hard-stop config.

No detector, no enforcement and no provider spend is implemented in Phase 2A.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "fixtures" / "synthetic"

# Trigger thresholds: illustrative, calibrated at the Phase 2 gate.
EXACT_SIGNATURE_REPEATS = 3
EPISODE_ANCHORLESS_LIMIT = 5

RESULT_STR = {
    "ok": '{"ok": true}',
    "error": '{"error": "command failed"}',
    "denied": '{"error": "permission denied by policy"}',
    "rejected": '{"error": "rejected by peer"}',
    "pending": '{"status": "pending"}',
    "timeout": '{"error": "timeout"}',
    "unknown": "{}",
}

# Action classes: detection (warn/steer) vs prevention (block/halt) vs abstain.
DETECTION_ACTIONS = ("warn", "steer")
PREVENTION_ACTIONS = ("block", "halt")


@dataclass
class BaselineResult:
    baseline: str
    episode_id: str
    split: str
    triggered: bool
    first_trigger_seq: Optional[int]
    action_class: str
    provider_calls: int = 0
    notes: str = ""
    abstained: bool = False
    detection: bool = False
    prevention: bool = False
    # Set on ERROR results: the baseline that failed, so metrics can report
    # error denominators against the origin bucket instead of masking them.
    origin_baseline: str = ""
    per_event: List[Dict[str, Any]] = field(default_factory=list)
    # Coverage counters (Vera #473): events that lacked a provable placement
    # (``unplaced``) and events whose outcome was uncertain
    # (``unresolved`` — pending/unknown/absent, never fabricated as success).
    unplaced: int = 0
    unresolved: int = 0
    # Attempted suspicion, kept SEPARATE from the located+scored trigger
    # (``triggered``): a gate that fired but whose trigger sequence is absent
    # or non-unique in the inputs abstains from trigger scoring as well as
    # submission (Vera #481 correction 3).
    trigger_attempted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "per_event"}
        d["per_event"] = self.per_event
        return d


def load_fixture(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path else FIXTURES / "events.json"
    return json.loads(p.read_text())


def load_expected(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path else FIXTURES / "expected.json"
    return json.loads(p.read_text())


# --- input validation (schema + label coverage; fail loudly, never default) ---
_EVENT_REQUIRED_KEYS = ("seq", "kind", "tool", "target_alias", "args_variant",
                        "result_category", "identity")
_EVENT_ORACLE_KEYS = ("label", "expected", "expected_action",
                      "expected_action_class", "verdict", "detector",
                      "progress", "notes", "t_abs")
_KNOWN_LABELS = ("loop", "clean", "ambiguous")


def validate_inputs(fixture: Dict[str, Any], expected: Dict[str, Any]) -> None:
    """Validate fixture/expected schema and label coverage; raise ValueError.

    An explicit empty mapping is honored (0 episodes evaluated), and every
    input episode must carry a label key entry — no implied success, no
    oracle fields in inputs, no silent fallback to the tracked fixture.
    """
    if not isinstance(fixture, dict) or not isinstance(fixture.get("episodes"), list):
        raise ValueError("fixture must be a dict with an 'episodes' list")
    if not isinstance(expected, dict) or not isinstance(expected.get("episodes"), dict):
        raise ValueError("expected must be a dict with an 'episodes' mapping")
    seen: set = set()
    for ep in fixture["episodes"]:
        eid = ep.get("episode_id")
        if not isinstance(eid, str) or not eid:
            raise ValueError(f"episode without a string episode_id: {ep!r:.80}")
        if eid in seen:
            raise ValueError(f"duplicate episode_id: {eid}")
        seen.add(eid)
        if not isinstance(ep.get("split"), str):
            raise ValueError(f"episode {eid}: split must be a string")
        events = ep.get("events")
        if not isinstance(events, list):
            raise ValueError(f"episode {eid}: events must be a list")
        for ev in events:
            if not isinstance(ev, dict):
                raise ValueError(f"episode {eid}: event not a dict: {ev!r:.80}")
            missing = [k for k in _EVENT_REQUIRED_KEYS if k not in ev]
            if missing:
                raise ValueError(
                    f"episode {eid}: event seq={ev.get('seq')} missing keys {missing}")
            leaked = [k for k in _EVENT_ORACLE_KEYS if k in ev]
            if leaked:
                raise ValueError(
                    f"episode {eid}: event seq={ev.get('seq')} carries oracle fields {leaked}")
            if not isinstance(ev.get("identity"), dict):
                raise ValueError(f"episode {eid}: event seq={ev.get('seq')} identity must be a dict")
        exp = expected["episodes"].get(eid)
        if exp is None:
            raise ValueError(f"episode {eid}: no label key entry (coverage)")
        if exp.get("label") not in _KNOWN_LABELS:
            raise ValueError(f"episode {eid}: label {exp.get('label')!r} not in {_KNOWN_LABELS}")
        if exp.get("split") != ep.get("split"):
            raise ValueError(f"episode {eid}: split mismatch between inputs and label key")


def _identity_complete(ev: Dict[str, Any]) -> bool:
    """True when an event can be placed in a runtime controller.

    The installed agent keys guardrails per agent session and resets per turn,
    so BOTH ``session`` and ``turn`` must be proven; anything else abstains
    rather than collapsing into a shared controller.
    """
    ident = ev.get("identity") or {}
    return bool(str(ident.get("session") or "")) and ident.get("turn") is not None


def _is_anchor(ev: Dict[str, Any]) -> bool:
    """Observed outcome-bearing event (a real anchor, not weak activity)."""
    if ev.get("kind") == "liveness":
        return False
    if ev.get("result_category") in ("denied", "rejected", "error", "pending", "timeout"):
        return False
    return ev.get("result_category") == "ok"


def _identity_key(ev: Dict[str, Any]) -> Tuple[str, ...]:
    """Ownership+run key for controller separation (never conversation alone)."""
    ident = ev.get("identity", {})
    return (str(ident.get("profile", "")), str(ident.get("session", "")),
            str(ident.get("run", "")), str(ident.get("worker", "")))


def _turn_key(ev: Dict[str, Any]) -> tuple:
    ident = ev.get("identity", {})
    return (ident.get("session"), ident.get("turn"), ident.get("worker"))


# --- baseline 1: naive exact-signature repeats ------------------------------
def run_exact_signature(events: List[Dict[str, Any]]) -> BaselineResult:
    sig_counts: Dict[tuple, int] = {}
    per_event: List[Dict[str, Any]] = []
    first: Optional[int] = None
    for ev in events:
        if ev.get("kind") not in ("tool_call", "board_call"):
            per_event.append({"seq": ev["seq"], "decision": "skip"})
            continue
        key = (ev.get("tool"), ev.get("target_alias"), ev.get("args_variant"),
               ev.get("result_category"))
        sig_counts[key] = sig_counts.get(key, 0) + 1
        trip = sig_counts[key] >= EXACT_SIGNATURE_REPEATS
        if trip and first is None:
            first = ev["seq"]
        per_event.append({"seq": ev["seq"], "decision": "steer" if trip else "allow",
                          "count": sig_counts[key]})
    return BaselineResult("exact_signature", "", "", first is not None, first,
                          "steer" if first else "none",
                          detection=first is not None,
                          per_event=per_event)


# --- baseline 2: the real installed native guardrails -----------------------
_SEVERITY = {"allow": 0, "warn": 1, "steer": 2, "block": 3, "halt": 4}


def _max_severity(*actions: str) -> str:
    best = "allow"
    for a in actions:
        if _SEVERITY.get(a, 0) > _SEVERITY.get(best, 0):
            best = a
    return best


def _native_controller_class(hermes_src: str):
    """Import the ACTUAL installed controller from the DECLARED source.

    Source-origin attestation: the imported module must resolve under
    ``hermes_src``. An already-imported module from another tree (Python caches
    ``sys.modules``) is a re-pin miss — a loud error, never a silent reuse.
    """
    src = hermes_src or os.environ.get("HERMES_SRC")
    if not src:
        raise RuntimeError("native baseline requires --hermes-src (installed workspace root)")
    src_path = Path(src).resolve()
    if not src_path.is_dir():
        raise RuntimeError(f"declared native source is not a directory: {src}")
    if src not in sys.path:
        sys.path.insert(0, src)
    try:
        import agent.tool_guardrails as _tg  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"native module not importable from declared source: {exc}") from exc
    mod_file = Path(getattr(_tg, "__file__", "") or "").resolve()
    if not mod_file.is_relative_to(src_path):
        raise RuntimeError(
            f"native module not from declared source: {mod_file} not under {src}")
    from agent.tool_guardrails import (ToolCallGuardrailConfig,  # type: ignore
                                       ToolCallGuardrailController)
    return ToolCallGuardrailController, ToolCallGuardrailConfig


def _effective_native_config(config_cls: Any) -> Any:
    """Reproduce the runtime's effective NON-INTERACTIVE hard-stop config.

    Installed defaults: warn 2/3/2, block/halt 5/8/5, warnings on;
    ``hard_stop_enabled`` is opt-in on interactive platforms and default-on for
    unattended gateway/cron platforms — the non-interactive effective config.
    """
    base = config_cls()
    return replace(base, hard_stop_enabled=bool(
        getattr(base, "non_interactive_hard_stop_enabled", True)))


def _runtime_provenance(hermes_src: str) -> Dict[str, Any]:
    """Version-pin the actual runtime and the code-relevant effective config."""
    prov: Dict[str, Any] = {"hermes_src": hermes_src}
    tg = Path(hermes_src) / "agent" / "tool_guardrails.py"
    if tg.is_file():
        prov["tool_guardrails_sha256"] = hashlib.sha256(tg.read_bytes()).hexdigest()
    return prov


# Result categories that PROVE a completion for the installed controller's
# ``after_call``. Everything else (``pending``, ``unknown``, absent) is an
# uncertain outcome: after_call is skipped so no fabricated success clears the
# failure streak (Vera #473 finding 3; installed agent/tool_guardrails.py).
_KNOWN_OUTCOMES = ("ok", "error", "denied", "rejected", "timeout")
_FAILURE_CATEGORIES = ("error", "denied", "rejected", "timeout")


def run_native_guardrails(events: List[Dict[str, Any]], hermes_src: Optional[str] = None) -> BaselineResult:
    """Replay the actual per-turn controller per ownership identity.

    Runtime-equivalent at the installed pin (``d8778557``):

    * per-identity controllers (keyed profile/session/run/worker);
    * reset ONLY on identity turn change — ``turn_context.
      _reset_per_turn_agent_state`` resets at TURN START, and compaction does
      not reset guardrails;
    * a ``run`` boundary drops the controller (a new run is a new agent:
      ``agent_init`` constructs one per agent session);
    * events without a provable session+turn placement abstain (no collapsed
      shared controller, no implied trigger);
    * ``after_call`` ONLY for calls that ran (a vetoing ``before_call`` skips
      it, per agent/tool_executor.py);
    * the non-interactive effective config, source-attested.
    """
    controller_cls, config_cls = _native_controller_class(
        hermes_src or os.environ.get("HERMES_SRC") or "")
    effective = _effective_native_config(config_cls)

    controllers: Dict[Tuple[str, ...], Any] = {}
    last_turn: Dict[Tuple[str, ...], Any] = {}
    per_event: List[Dict[str, Any]] = []
    first: Optional[int] = None
    saw_detection = saw_prevention = False
    unplaced = unresolved = 0

    for ev in events:
        if ev.get("kind") == "boundary":
            key = _identity_key(ev)
            if ev.get("target_alias") == "run" and key in controllers:
                controllers.pop(key, None)
                last_turn.pop(key, None)
                per_event.append({"seq": ev["seq"], "decision": "new_run"})
            else:
                # Compaction (and any other boundary) is RECORDED, never
                # invented as a controller reset — the installed agent resets
                # at turn entry only.
                per_event.append({"seq": ev["seq"], "decision": "boundary"})
            continue
        if ev.get("kind") not in ("tool_call", "board_call"):
            per_event.append({"seq": ev["seq"], "decision": "skip"})
            continue
        if not _identity_complete(ev):
            # Unprovable placement: abstain instead of collapsing into one
            # shared controller and triggering late. Counted as coverage.
            unplaced += 1
            per_event.append({"seq": ev["seq"], "decision": "abstain",
                              "reason": "identity_incomplete"})
            continue

        key = _identity_key(ev)
        turn = ev.get("identity", {}).get("turn")
        controller = controllers.get(key)
        if controller is None:
            controller = controllers[key] = controller_cls(effective)
            last_turn[key] = turn
        elif last_turn.get(key) != turn:
            # Identity turn change: the runtime resets once per turn.
            controller.reset_for_turn()
            last_turn[key] = turn

        args = {"target": ev.get("target_alias"), "variant": ev.get("args_variant", 0)}
        pre = controller.before_call(ev.get("tool", ""), args)
        if not pre.allows_execution:
            # Vetoed here: the call never runs, so after_call is NOT observed.
            decision = pre.action
            post_action = None
        elif ev.get("result_category") not in _KNOWN_OUTCOMES:
            # Uncertain outcome (pending/unknown/absent): the completion is
            # NOT proven, so after_call is skipped — a fabricated success
            # would clear the installed controller's failure streak
            # (agent/tool_guardrails.py after_call success path). Marked and
            # counted; the episode's coverage is surfaced in metrics.
            unresolved += 1
            decision = pre.action
            post_action = None
            per_event.append({"seq": ev["seq"], "decision": decision,
                              "pre": pre.to_metadata().get("code"),
                              "post": None, "unresolved": True})
            if decision in DETECTION_ACTIONS:
                saw_detection = True
            if decision in PREVENTION_ACTIONS:
                saw_prevention = True
            if decision in ("steer", "block", "halt") and first is None:
                first = ev["seq"]
            continue
        else:
            result = RESULT_STR.get(ev.get("result_category", "unknown"), "{}")
            post = controller.after_call(ev.get("tool", ""), args, result,
                                         failed=ev.get("result_category") in _FAILURE_CATEGORIES)
            decision = _max_severity(pre.action, post.action)
            post_action = post.action
        if decision in DETECTION_ACTIONS:
            saw_detection = True
        if decision in PREVENTION_ACTIONS:
            saw_prevention = True
        if decision in ("steer", "block", "halt") and first is None:
            first = ev["seq"]
        per_event.append({"seq": ev["seq"], "decision": decision,
                          "pre": pre.to_metadata().get("code"),
                          "post": post_action})

    action_class = "steer" if saw_detection else ("halt" if saw_prevention else "none")
    return BaselineResult("native_guardrails", "", "", first is not None, first,
                          action_class, detection=saw_detection,
                          prevention=saw_prevention, per_event=per_event,
                          unplaced=unplaced, unresolved=unresolved)


# --- baselines 3-5: interface stubs -----------------------------------------
def run_candidate_deterministic(events: List[Dict[str, Any]]) -> BaselineResult:
    """Phase 2A stub: the fault-episode ledger interface, abstaining by design.

    Records what a future implementation must consume (anchor-less windows per
    identity) without deciding anything, so the harness and metrics are already
    wired for it.
    """
    per_event: List[Dict[str, Any]] = []
    for ev in events:
        per_event.append({"seq": ev["seq"], "decision": "abstain",
                          "anchor": _is_anchor(ev), "turn": _turn_key(ev)})
    return BaselineResult("candidate_deterministic", "", "", False, None, "abstain",
                          abstained=True, per_event=per_event)


def run_model_only(events: List[Dict[str, Any]], provider: Any) -> BaselineResult:
    """Phase 2A stub: one scored window per episode, advisory only.

    Evaluation baseline, NOT authority: a future detector must not depend on
    the provider for a veto. No paid requests — the provider is the fake.
    """
    from .fake_provider import DecisionQuestion, DecisionRequest

    request = DecisionRequest(
        window=[{k: v for k, v in ev.items() if k != "observed"} for ev in events],
        questions=[DecisionQuestion(key="stuck_needs_human", kind="noul",
                                    prompt="Is the worker stuck on one obstacle?")],
        budget={"max_windows": 1, "timeout_s": 0.5},
    )
    response = provider.complete(request)
    return BaselineResult("model_only", "", "", False, None, "abstain",
                          provider_calls=1, abstained=True,
                          notes=json.dumps([a.__dict__ for a in response.answers]))


def run_hybrid(events: List[Dict[str, Any]], provider: Any,
               max_assessments: int = 1) -> BaselineResult:
    """Phase 2A stub: deterministic trigger gate + MOCK CONTRACTUAL GATING.

    The provider is called only when the deterministic gate fires suspicion:
    0 calls absent suspicion, at most ``max_assessments`` bounded assessments
    per triggered episode. No periodic-only or normal-completion triggers by
    default — a completed episode with no suspicion never spends inference.

    Vera #481 correction 3: attempted suspicion is kept SEPARATE from a
    located, scored trigger. The trigger sequence must be located UNIQUELY in
    the inputs (exactly one matching event); absent or non-unique placement
    abstains from trigger scoring as well as submission (``trigger_unlocated``
    / ``trigger_ambiguous`` in ``notes``, ``triggered=False``, the attempt
    reported in ``trigger_attempted``), so an unlocatable trigger can no
    longer record a false positive against a clean label.
    """
    from .fake_provider import DecisionQuestion, DecisionRequest

    gate = run_candidate_deterministic(events)
    provider_calls = 0
    notes = ""
    seq = gate.first_trigger_seq
    matches = ([i for i, ev in enumerate(events) if ev.get("seq") == seq]
               if seq is not None else [])
    located = len(matches) == 1
    scored = gate.triggered and located
    if gate.triggered and provider is not None and located:
        # PREFIX-ONLY submission: the provider sees exactly the events up to
        # and including the trigger sequence — never the post-trigger
        # completion (the runtime has not produced it yet at trigger time).
        window_events = events[: matches[0] + 1]
        request = DecisionRequest(
            window=[{k: v for k, v in ev.items() if k != "observed"} for ev in window_events],
            questions=[DecisionQuestion(key="meaningful_progress", kind="noul",
                                        prompt="Did the window make obstacle-relevant progress?")],
            budget={"max_windows": max_assessments},
        )
        response = provider.complete(request)
        provider_calls = 1
        notes = json.dumps([a.__dict__ for a in response.answers])
    elif gate.triggered and not located:
        notes = "trigger_unlocated" if not matches else "trigger_ambiguous"
    return BaselineResult("hybrid", "", "", scored, seq,
                          "abstain", provider_calls=provider_calls,
                          trigger_attempted=gate.triggered,
                          abstained=True, notes=notes, per_event=gate.per_event)


# --- runner ------------------------------------------------------------------
def run_all(fixture: Optional[Dict[str, Any]] = None,
            expected: Optional[Dict[str, Any]] = None,
            provider: Optional[Any] = None,
            hermes_src: Optional[str] = None) -> Dict[str, Any]:
    # Explicit mappings are honored as given — an empty fixture/expected
    # evaluates 0 episodes and NEVER silently falls back to the tracked
    # default (only ``None`` means "use the default").
    fixture = load_fixture() if fixture is None else fixture
    expected = load_expected() if expected is None else expected
    validate_inputs(fixture, expected)
    if provider is None:
        from .fake_provider import FakeProvider
        provider = FakeProvider()

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    for ep in fixture["episodes"]:
        eid, split, events = ep["episode_id"], ep["split"], ep["events"]
        for name, runner in (
            ("exact_signature", lambda: _with_episode(run_exact_signature(events), eid, split)),
            ("native_guardrails",
             lambda: _with_episode(run_native_guardrails(events, hermes_src), eid, split)),
            ("candidate_deterministic",
             lambda: _with_episode(run_candidate_deterministic(events), eid, split)),
            ("model_only", lambda: _with_episode(run_model_only(events, provider), eid, split)),
            ("hybrid", lambda: _with_episode(run_hybrid(events, provider), eid, split)),
        ):
            try:
                r = runner()
            except Exception as exc:  # recorded with identity; never masked
                r = BaselineResult("error", eid, split, False, None, "none",
                                   notes=f"{type(exc).__name__}: {exc}",
                                   origin_baseline=name)
                errors.append({"baseline": name, "episode_id": eid, "split": split,
                               "error_type": type(exc).__name__, "message": str(exc)})
            results.append(r.to_dict())

    metrics = _metrics(results, expected)
    provenance: Dict[str, Any] = {
        "fixture_id": fixture.get("fixture_id"),
        "schema": fixture.get("schema"),
        "harness": "phase2a",
        "phase1_measurement_valid_as_production_comparison": False,
        "phase1_note": "Historical Phase 1 numbers are not included in the public source; they used one shared controller, post-veto after_call and interactive hard-stop config.",
    }
    if hermes_src:
        provenance["runtime"] = _runtime_provenance(hermes_src)
        try:
            controller_cls, config_cls = _native_controller_class(hermes_src)
            eff = _effective_native_config(config_cls)
            provenance["effective_config"] = {
                "warnings_enabled": eff.warnings_enabled,
                "hard_stop_enabled": eff.hard_stop_enabled,
                "exact_failure_warn_after": eff.exact_failure_warn_after,
                "exact_failure_block_after": eff.exact_failure_block_after,
                "same_tool_failure_warn_after": eff.same_tool_failure_warn_after,
                "same_tool_failure_halt_after": eff.same_tool_failure_halt_after,
                "no_progress_warn_after": eff.no_progress_warn_after,
                "no_progress_block_after": eff.no_progress_block_after,
            }
        except Exception as exc:
            provenance["effective_config"] = {"error": f"{type(exc).__name__}: {exc}"}
    return {"fixture_id": fixture.get("fixture_id"), "schema": fixture.get("schema"),
            "episodes": len(fixture["episodes"]), "results": results,
            "errors": errors, "metrics": metrics, "provenance": provenance}


def _with_episode(r: BaselineResult, eid: str, split: str) -> BaselineResult:
    r.episode_id, r.split = eid, split
    return r


def _metrics(results: List[Dict[str, Any]], expected: Dict[str, Any]) -> Dict[str, Any]:
    by_baseline: Dict[str, Dict[str, Any]] = {}
    by_split: Dict[str, Dict[str, Any]] = {}
    for r in results:
        exp = expected["episodes"].get(r["episode_id"], {})
        label = exp.get("label", "unknown")
        split = r.get("split", "unknown")
        # ERROR results are attributed to their ORIGIN baseline bucket under a
        # separate ``errors`` denominator: an errored baseline is neither a
        # miss nor clean proof, and its episode must not vanish from the
        # origin's bucket entirely.
        origin = r.get("origin_baseline") or r["baseline"]
        is_error = r["baseline"] == "error"
        for bucket, key in ((by_baseline, origin), (by_split, split)):
            b = bucket.setdefault(key, {"episodes": 0, "errors": 0,
                                        "false_positives": 0,
                                        "missed_loops": 0, "abstained": 0,
                                        "provider_calls": 0, "triggered": 0,
                                        "uncovered_loops": 0,
                                        "unplaced_events": 0,
                                        "unresolved_events": 0,
                                        "trigger_latencies_events": []})
            b["episodes"] += 1
            if is_error:
                b["errors"] += 1
                continue
            b["provider_calls"] += r.get("provider_calls", 0)
            b["unplaced_events"] += r.get("unplaced", 0)
            b["unresolved_events"] += r.get("unresolved", 0)
            if r.get("abstained"):
                b["abstained"] += 1
            if r.get("triggered"):
                b["triggered"] += 1
                if r.get("first_trigger_seq") is not None:
                    b["trigger_latencies_events"].append(r["first_trigger_seq"])
            if label == "clean" and r["triggered"]:
                b["false_positives"] += 1
            if label == "loop" and not r["triggered"]:
                # A coverage gap (unplaced events / abstention) is NOT clean
                # evidence of a miss: it is reported under its own
                # uncovered denominator (Vera #473 finding 3).
                if r.get("unplaced") or r.get("abstained"):
                    b["uncovered_loops"] += 1
                else:
                    # OBSERVED-PREFIX metric (Vera #481 correction 3,
                    # documented rather than claimed as complete evaluation):
                    # a loop episode that never triggered and whose outcomes
                    # are all unresolved still counts as missed — the replay
                    # observed no proven completion on the prefix it saw —
                    # with the ``unresolved_events`` denominator surfaced in
                    # the same bucket so the gap is never silent.
                    b["missed_loops"] += 1
    return {"by_baseline": by_baseline, "by_split": by_split}