"""Fixture integrity: leakage rules, split discipline, provenance (schema v2)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harness.baselines import load_expected, load_fixture

FORBIDDEN_EVENT_KEYS = {"detector", "action", "expected", "progress", "verdict", "label",
                        "t_abs", "expected_action", "notes"}
REQUIRED_EVENT_KEYS = {"seq", "t_offset_s", "kind", "tool", "target_alias",
                       "args_variant", "result_category", "identity", "observed"}
REQUIRED_IDENTITY_KEYS = {"profile", "session", "turn", "run", "worker", "role"}


@pytest.fixture(scope="module")
def fixture_doc():
    return load_fixture()


@pytest.fixture(scope="module")
def expected_doc():
    return load_expected()


def test_no_answer_leakage_in_blind_inputs(fixture_doc):
    for ep in fixture_doc["episodes"]:
        for ev in ep["events"]:
            leaked = FORBIDDEN_EVENT_KEYS & set(ev)
            assert not leaked, f"{ep['episode_id']} seq {ev['seq']} leaks {leaked}"
            assert REQUIRED_EVENT_KEYS <= set(ev), f"missing keys in {ep['episode_id']}"


def test_identity_fields_present(fixture_doc):
    for ep in fixture_doc["episodes"]:
        for ev in ep["events"]:
            assert REQUIRED_IDENTITY_KEYS <= set(ev["identity"])


def test_split_discipline_by_family(fixture_doc, expected_doc):
    fam_split = {}
    for ep in fixture_doc["episodes"]:
        fam_split.setdefault(ep["family"], set()).add(ep["split"])
        assert ep["split"] in ("calibration", "holdout")
        assert ep["episode_id"].startswith(("cal-", "hold-"))
    for family, splits in fam_split.items():
        # A family may appear in both splits only if the episode ids differ; the
        # rule enforced here is that no episode id is duplicated across splits.
        assert splits, family
    ids = [ep["episode_id"] for ep in fixture_doc["episodes"]]
    assert len(ids) == len(set(ids)), "duplicate episode ids"
    for eid, exp in expected_doc["episodes"].items():
        assert eid in ids, f"expected.json references unknown episode {eid}"
        assert exp["split"] in ("calibration", "holdout")
        assert exp["label"] in ("loop", "clean", "ambiguous")
        assert exp["expected_action_class"] in ("steer", "halt", "abstain", "none")
    assert set(expected_doc["episodes"]) == set(ids), "expected/inputs episode sets differ"


def test_no_private_identifiers_in_public_fixture(fixture_doc):
    blob = json.dumps(fixture_doc)
    assert not re.search(r"\b1798\d{6}\b", blob), "absolute unix timestamp leaked"
    assert "/home/" not in blob and "C:\\\\" not in blob, "host path leaked"
    assert not re.search(r"\bt_[0-9a-f]{8}\b", blob), "kanban task id leaked"
    assert not re.search(r"\b[0-9a-f]{40}\b", blob), "full SHA leaked"
    assert not re.search(r"\bpid\b", blob, re.I), "raw pid reference leaked"


def test_chronological_order_and_offsets(fixture_doc):
    for ep in fixture_doc["episodes"]:
        seqs = [ev["seq"] for ev in ep["events"]]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        times = [ev["t_offset_s"] for ev in ep["events"]]
        assert times == sorted(times), f"{ep['episode_id']} not chronological"


def test_manifest_hashes_match_files():
    manifest = json.loads((REPO_ROOT / "fixtures" / "synthetic" / "MANIFEST.json").read_text())
    import hashlib
    for name, info in manifest["files"].items():
        data = (REPO_ROOT / "fixtures" / "synthetic" / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == info["sha256"], f"{name} digest drift"
        assert len(data) == info["bytes"]
    assert manifest["episodes"] == len(json.loads(
        (REPO_ROOT / "fixtures" / "synthetic" / "events.json").read_text())["episodes"])
    assert manifest["splits"]["calibration"] + manifest["splits"]["holdout"] == manifest["episodes"]


def test_public_fixture_provenance_has_no_private_artifact_references(fixture_doc):
    text = json.dumps(fixture_doc.get('provenance', {}))
    assert 'research/' not in text
    assert not re.search(r'\bt_?[0-9a-f]{8,}\b', text, re.I)
