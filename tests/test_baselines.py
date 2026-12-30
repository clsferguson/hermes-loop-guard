"""Baseline runner: reproducible results across all five baselines and 11 episodes.

Phase 2A: metrics split by baseline AND split; hybrid trigger-gated provider
calls; honest errors with identity; provenance pinning.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harness.baselines import (BaselineResult, load_expected, load_fixture, run_all,
                               run_candidate_deterministic, run_exact_signature)
from harness.fake_provider import FakeProvider, RecordingProvider
from harness.isolation import NetworkGuard
from tests.conftest import installed_workspace

BASELINES = {"exact_signature", "native_guardrails", "candidate_deterministic",
             "model_only", "hybrid"}


@pytest.fixture(scope="module")
def hermes_src():
    src = installed_workspace()
    if src is None:
        pytest.skip("installed Hermes workspace not found")
    return src


def test_run_all_covers_every_baseline_and_episode(hermes_src):
    fixture, expected = load_fixture(), load_expected()
    with NetworkGuard():
        results = run_all(fixture, expected, hermes_src=hermes_src)
    assert len(results["results"]) == len(fixture["episodes"]) * len(BASELINES)
    assert {r["baseline"] for r in results["results"]} == BASELINES
    assert set(results["metrics"]["by_baseline"]) == BASELINES
    for m in results["metrics"]["by_baseline"].values():
        assert m["episodes"] == len(fixture["episodes"])
    assert set(results["metrics"]["by_split"]) == {"calibration", "holdout"}
    assert results["errors"] == []
    # Phase 1 measurement is explicitly invalid as a production comparison.
    assert results["provenance"]["phase1_measurement_valid_as_production_comparison"] is False


def test_exact_signature_triggers_on_retry_family_stall():
    fixture = load_fixture()
    ep = next(e for e in fixture["episodes"] if e["episode_id"] == "cal-retry-stall")
    r = run_exact_signature(ep["events"])
    assert r.triggered and r.first_trigger_seq is not None


def test_exact_signature_is_blind_to_varied_arguments():
    """Documents the known gap: identical-signature counting cannot see spread."""
    fixture = load_fixture()
    ep = next(e for e in fixture["episodes"] if e["episode_id"] == "cal-varied-args")
    r = run_exact_signature(ep["events"])
    assert not r.triggered, "naive exact-signature must miss varied-argument denials"


def test_native_guardrails_is_not_equivalent_to_exact_signature(hermes_src):
    fixture = load_fixture()
    with NetworkGuard():
        results = run_all(fixture, load_expected(), hermes_src=hermes_src)
    by: dict[str, dict] = {}
    for r in results["results"]:
        by.setdefault(r["episode_id"], {})[r["baseline"]] = r

    retry = by["cal-retry-stall"]
    assert retry["native_guardrails"]["triggered"], "native must steer the repeated denial"
    assert retry["exact_signature"]["triggered"]

    # Non-equivalence is measured on decision PATTERNS, not just trigger booleans:
    # the native controller grades warn -> steer within a turn and resets per turn,
    # while the naive baseline counts raw repeats and ignores turn boundaries.
    differing = [eid for eid, d in by.items()
                 if [e.get("decision") for e in d["exact_signature"]["per_event"]]
                 != [e.get("decision") for e in d["native_guardrails"]["per_event"]]
                 if d["native_guardrails"]["per_event"]]
    assert differing, "native guardrails and exact signature produced identical verdicts"

    # The native baseline really imported the installed controller.
    import agent.tool_guardrails as tg
    assert Path(tg.__file__).is_relative_to(Path(hermes_src)), tg.__file__


def test_candidate_and_model_stubs_abstain(hermes_src):
    fixture = load_fixture()
    with NetworkGuard():
        results = run_all(fixture, load_expected(), hermes_src=hermes_src)
    for r in results["results"]:
        if r["baseline"] in ("candidate_deterministic", "model_only", "hybrid"):
            assert r["action_class"] == "abstain"
            assert not r["triggered"]
            assert r["abstained"] is True
    model = [r for r in results["results"] if r["baseline"] == "model_only"]
    assert all(r["provider_calls"] == 1 for r in model)


def test_recording_provider_counts_no_extra_inference(hermes_src):
    """Phase 2A: model_only spends 1 call/episode; hybrid is trigger-gated and
    the stub never triggers, so it spends 0. Total = 11, nothing else."""
    fixture = load_fixture()
    inner = FakeProvider({"stuck_needs_human": {"value": 0.9, "confidence": 0.8}})
    rec = RecordingProvider(inner)
    with NetworkGuard():
        run_all(fixture, load_expected(), provider=rec, hermes_src=hermes_src)
    assert rec.calls == 11


def test_results_are_deterministic_across_runs(hermes_src):
    fixture, expected = load_fixture(), load_expected()
    with NetworkGuard():
        a = run_all(fixture, expected, hermes_src=hermes_src)
        b = run_all(fixture, expected, hermes_src=hermes_src)
    assert a["results"] == b["results"]
    assert a["metrics"] == b["metrics"]


def test_broken_baseline_does_not_kill_the_run(monkeypatch):
    import harness.baselines as bl
    fixture, expected = load_fixture(), load_expected()
    subset = {"episodes": fixture["episodes"][:2]}
    monkeypatch.setattr(bl, "run_exact_signature",
                        lambda events: (_ for _ in ()).throw(RuntimeError("boom")))
    with NetworkGuard():
        results = bl.run_all(subset, expected, hermes_src=None)
    errs = [r for r in results["results"] if r["baseline"] == "error"]
    assert errs and any("boom" in r["notes"] for r in errs)
    # The failing identity is recorded, not masked.
    assert any(e["baseline"] == "exact_signature" and "boom" in e["message"]
               for e in results["errors"])
    # The remaining baselines still completed.
    assert len(results["results"]) == 2 * 5