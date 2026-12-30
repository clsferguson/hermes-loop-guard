"""Fake model/provider interface contract (Phase 1: contract only, no inference).

The point of this module is to fix the *shape* a real decision-model adapter must
satisfy so the baseline runner can measure candidates without a key, without
network and without spending. Nothing here calls a provider.

Contract (mirrors the OpenRouter Decisions API shape recorded in research, but
is provider-agnostic):

    complete(request: DecisionRequest) -> DecisionResponse

* ``DecisionRequest`` carries ONLY a sanitized event window (no raw args,
  results, transcript, paths or credentials) plus a typed question set.
* ``DecisionResponse`` carries per-question ``probability``/``choice``/``score``
  with an explicit ``confidence`` and an ``unknown`` allowance — a model that
  abstains must be representable, because the guard must abstain on unknown
  identity/context rather than hard-stop.
* ``FakeProvider`` answers deterministically from a fixture table so baseline
  runs are reproducible; ``RecordingProvider`` wraps it to count calls, which is
  how the "no additional inference" check is measured.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol


@dataclass(frozen=True)
class DecisionQuestion:
    key: str
    kind: str  # "noul" | "choice" | "score"
    prompt: str


@dataclass(frozen=True)
class DecisionRequest:
    window: List[Dict[str, Any]]
    questions: List[DecisionQuestion]
    budget: Dict[str, Any] = field(default_factory=dict)

    def sanitized(self) -> Dict[str, Any]:
        """What a provider is allowed to see (leakage-checked by tests)."""
        return {
            "window": self.window,
            "questions": [q.key for q in self.questions],
            "budget": self.budget,
        }


@dataclass(frozen=True)
class DecisionAnswer:
    key: str
    value: Any
    confidence: float
    unknown: bool = False


@dataclass(frozen=True)
class DecisionResponse:
    answers: List[DecisionAnswer]
    provider: str = "fake"
    latency_ms: float = 0.0


class Provider(Protocol):
    name: str

    def complete(self, request: DecisionRequest) -> DecisionResponse: ...


class FakeProvider:
    """Deterministic, offline provider backed by a fixture table."""

    name = "fake"

    def __init__(self, table: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        self.table = table or {}
        self.calls: List[DecisionRequest] = []

    def complete(self, request: DecisionRequest) -> DecisionResponse:
        self.calls.append(request)
        answers: List[DecisionAnswer] = []
        for q in request.questions:
            hit = self.table.get(q.key)
            if hit is None:
                answers.append(DecisionAnswer(key=q.key, value=None,
                                              confidence=0.0, unknown=True))
            else:
                answers.append(DecisionAnswer(key=q.key, value=hit.get("value"),
                                              confidence=float(hit.get("confidence", 0.0)),
                                              unknown=bool(hit.get("unknown", False))))
        return DecisionResponse(answers=answers, provider=self.name)

    @classmethod
    def from_fixture(cls, path: Path) -> "FakeProvider":
        return cls(json.loads(Path(path).read_text()))


class RecordingProvider:
    """Wraps a provider and counts calls — the 'no additional inference' probe."""

    def __init__(self, inner: Provider) -> None:
        self.inner = inner
        self.calls = 0

    @property
    def name(self) -> str:
        return self.inner.name

    def complete(self, request: DecisionRequest) -> DecisionResponse:
        self.calls += 1
        return self.inner.complete(request)