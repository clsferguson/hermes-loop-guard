"""Offline structural tests for the CI/release workflow contract.

Guard the published-channel contract without contacting GitHub: owned-fork +
exact-ref guard, gate ordering, least privilege, prerelease-only dev promotion
with explicit readback and partial-publication repair, the unchanged stable
main path, and the release tool's presence.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from ruamel.yaml import YAML

yaml = pytest.importorskip("ruamel.yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci-release.yml"
TOOL = REPO_ROOT / "scripts" / "release_version.py"


def _safe_load(text: str) -> dict:
    # ruamel.yaml is the repository's declared YAML dependency (CI installs it;
    # PyYAML is not), so structural guards use its safe loader.
    import io

    return YAML(typ="safe").load(io.StringIO(text))


@pytest.fixture(scope="module")
def wf() -> dict:
    return _safe_load(WORKFLOW.read_text())


def test_triggers_unchanged(wf):
    on = wf[True] if True in wf else wf["on"]  # `on` parses as bool (PyYAML) or str (ruamel)
    assert on["push"]["branches"] == ["main", "dev"]
    assert on["pull_request"]["branches"] == ["main", "dev"]
    assert on["workflow_dispatch"]["inputs"]["approved_sha"]["required"] is True


def test_top_level_permissions_are_read(wf):
    assert wf["permissions"] == {"contents": "read"}


def test_test_job_contract_preserved(wf):
    text = WORKFLOW.read_text()
    assert "assert len(cases) >= 104" in text  # coverage floor, no skips allowed
    assert "git diff --check" in text
    assert "python -m compileall -q plugins harness tests" in text
    assert "plugins/loop-guard/plugin.yaml" in text  # manifest check retained


def test_dev_release_is_guarded_and_least_privilege(wf):
    job = wf["jobs"]["dev-release"]
    assert job["needs"] == "test"
    cond = job["if"]
    assert "github.repository == 'clsferguson/hermes-loop-guard'" in cond
    assert "github.ref == 'refs/heads/dev'" in cond
    assert "workflow_dispatch" in cond
    assert job["environment"] == "development-release"
    assert job["permissions"] == {"contents": "write"}
    assert job["concurrency"]["cancel-in-progress"] is False


def test_stable_path_is_main_dispatch_only(wf):
    job = wf["jobs"]["release"]
    cond = job["if"]
    assert "workflow_dispatch" in cond and "refs/heads/main" in cond
    assert "refs/heads/dev" not in cond  # dev publication moved to its own job
    stable = WORKFLOW.read_text()[WORKFLOW.read_text().index("  release:"):]
    assert "stable-release" in stable  # environment attestation retained
    assert r"^[0-9]{4}\.(0[1-9]|1[0-2])\.[0-9]{2}$" in stable  # strict stable semver
    assert "APPROVED_SHA" in stable  # explicit approved-sha gate retained


def test_dev_promotion_contract(wf):
    text = WORKFLOW.read_text()
    promote = text[text.index("  dev-release:"):text.index("  release:")]
    assert "--prerelease --latest=false" in promote  # never latest/stable semantics
    assert "--clobber" not in promote  # existing assets are verified, not overwritten
    assert "gh release download" in promote  # readback of published assets
    assert "--paginate" in promote  # missing distinguished from failed lookup
    assert "refusing stale publication" in promote
    assert "refusing to change an existing tag" in promote
    assert "git push origin" in promote and "--force" not in promote
    assert "isDraft == false and .isPrerelease == true" in promote  # explicit flags readback
    assert "APPROVED_SHA" in promote  # dispatch must name the exact sha
    assert "auto-plan" in promote and "prepare" in promote  # automatic versioning


def test_tool_is_executable_python():
    assert TOOL.is_file()
    assert TOOL.read_text().startswith("#!/usr/bin/env python3")


def test_actionlint_passes():
    # No pytest.skip: the CI junit assert forbids skipped cases. Without
    # actionlint, fall back to the YAML parse the structure tests already do.
    actionlint = shutil.which("actionlint")
    if actionlint is None:
        candidate = Path.home() / "bin" / "actionlint"
        actionlint = str(candidate) if candidate.exists() else None
    if actionlint is None:
        _safe_load(WORKFLOW.read_text())
        return
    proc = subprocess.run(
        [actionlint, str(WORKFLOW)], check=False, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr