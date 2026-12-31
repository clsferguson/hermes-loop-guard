"""Offline tests for the CalVer dev-channel release tool (scripts/release_version.py).

Covers collision-safe sequencing (stable-occupied slots, month rollover, no gap
reuse), retry idempotence (auto-plan tag reuse), manifest stamping with quoted
format preservation, deterministic candidate preparation across independent
checkouts, and the repository's live version surface.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL = REPO_ROOT / "scripts" / "release_version.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("lg_release_version", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lg_release_version"] = module
    spec.loader.exec_module(module)
    return module


rv = _load_tool()

MANIFEST_TEXT = (
    'name: loop-guard\n'
    'version: "2026.12.00-dev.1"\n'
    'description: "observe-only scaffold"\n'
    'author: "clsferguson"\n'
)


def _manifest(tmp_path: Path, version: str = "2026.12.00-dev.1") -> Path:
    path = tmp_path / "plugin.yaml"
    path.write_text(MANIFEST_TEXT.replace("2026.12.00-dev.1", version))
    return path


# --- live surface -------------------------------------------------------------

def test_live_manifest_version_is_dev_calver():
    manifest = REPO_ROOT / "plugins" / "loop-guard" / "plugin.yaml"
    version = rv.read_manifest_version(manifest)
    assert rv.DEV_RE.fullmatch(version)
    assert rv.tag_for(version) == f"v{version}"
    assert f'version: "{version}"' in manifest.read_text()  # quoted style preserved


def test_live_tag_shape_matches_workflow_regex():
    version = rv.read_manifest_version(REPO_ROOT / "plugins" / "loop-guard" / "plugin.yaml")
    assert re.fullmatch(r"v[0-9]{4}\.(0[1-9]|1[0-2])\.[0-9]{2}-dev\.[1-9][0-9]*", rv.tag_for(version))


# --- resolve --------------------------------------------------------------------

def test_resolve_first_unused_in_empty_slot():
    assert rv.resolve("2026.12", []) == "v2026.12.00-dev.1"


def test_resolve_skips_stable_occupied_slot():
    assert rv.resolve("2026.12", ["v2026.12.00"]) == "v2026.12.01-dev.1"


def test_resolve_advances_dev_sequence_within_slot():
    tags = ["v2026.12.00-dev.1", "v2026.12.00-dev.2"]
    assert rv.resolve("2026.12", tags) == "v2026.12.00-dev.3"


def test_resolve_never_reuses_gap():
    assert rv.resolve("2026.12", ["v2026.12.00-dev.3"]) == "v2026.12.00-dev.4"


def test_resolve_month_rollover_starts_at_zero():
    tags = [f"v2026.12.{nn:02d}" for nn in range(100)]
    assert rv.resolve("2027.01", tags) == "v2027.01.00-dev.1"


def test_resolve_rejects_bad_month():
    with pytest.raises(ValueError):
        rv.resolve("2026-12", [])


def test_resolve_defaults_to_current_utc_month():
    import datetime as dt

    assert rv.resolve(None, []).startswith(f"v{dt.datetime.now(dt.UTC):%Y.%m}.")


# --- read_tag_refs ----------------------------------------------------------------

def test_remote_tag_parser(tmp_path):
    f = tmp_path / "refs"
    f.write_text(f"{'a' * 40}\trefs/tags/v2026.12.00-dev.1\n")
    assert rv.read_tag_refs(f) == {"v2026.12.00-dev.1": "a" * 40}
    f.write_text(f"{'a' * 40}\trefs/tags/v2026.12.00-dev.1\n{'b' * 40}\trefs/tags/v2026.12.00-dev.1\n")
    with pytest.raises(ValueError):  # ambiguous duplicate
        rv.read_tag_refs(f)
    f.write_text("bad\trefs/heads/main\n")
    with pytest.raises(ValueError):  # unexpected reference
        rv.read_tag_refs(f)
    f.write_text("garbage line\n")
    with pytest.raises(ValueError):  # malformed line
        rv.read_tag_refs(f)


# --- auto_plan ----------------------------------------------------------------------

def test_auto_plan_reuses_tag_targeting_exact_sha(tmp_path):
    manifest = _manifest(tmp_path, "2026.12.00-dev.2")
    refs = {"v2026.12.00-dev.2": "b" * 40}
    assert rv.auto_plan(manifest, refs, "b" * 40, "2026-12-30") == "v2026.12.00-dev.2"


def test_auto_plan_advances_for_new_candidate(tmp_path):
    manifest = _manifest(tmp_path, "2026.12.00-dev.1")
    refs = {"v2026.12.00-dev.1": "a" * 40}
    assert rv.auto_plan(manifest, refs, "b" * 40, "2026-12-30") == "v2026.12.00-dev.2"


def test_auto_plan_refuses_conflicting_tag(tmp_path):
    # The committed version's tag sits at a different commit: advance past it.
    manifest = _manifest(tmp_path, "2026.12.00-dev.2")
    refs = {"v2026.12.00-dev.2": "a" * 40}
    assert rv.auto_plan(manifest, refs, "b" * 40, "2026-12-30") == "v2026.12.00-dev.3"


def test_auto_plan_month_rollover(tmp_path):
    manifest = _manifest(tmp_path, "2026.12.00-dev.1")
    refs = {"v2026.12.00-dev.1": "a" * 40}
    assert rv.auto_plan(manifest, refs, "b" * 40, "2027-01-01") == "v2027.01.00-dev.1"


def test_auto_plan_rejects_non_dev_manifest_and_bad_sha(tmp_path):
    with pytest.raises(ValueError):
        rv.auto_plan(_manifest(tmp_path, "2026.12.01"), {}, "b" * 40, "2026-12-30")
    with pytest.raises(ValueError):
        rv.auto_plan(_manifest(tmp_path), {}, "not-hex", "2026-12-30")


# --- stamp --------------------------------------------------------------------------

def test_stamp_preserves_quoted_style_and_is_idempotent(tmp_path):
    manifest = _manifest(tmp_path)
    rv.stamp("2026.12.00-dev.2", manifest)
    text = manifest.read_text()
    assert 'version: "2026.12.00-dev.2"' in text
    assert rv.read_manifest_version(manifest) == "2026.12.00-dev.2"
    rv.stamp("2026.12.00-dev.2", manifest)
    assert manifest.read_text() == text  # no churn on re-stamp


def test_stamp_preserves_unquoted_style(tmp_path):
    path = tmp_path / "plugin.yaml"
    path.write_text('name: loop-guard\nversion: 2026.12.00-dev.1\n')
    rv.stamp("2026.12.00-dev.2", path)
    assert "version: 2026.12.00-dev.2\n" in path.read_text()
    assert 'version: "' not in path.read_text()


def test_stamp_rejects_bad_inputs(tmp_path):
    manifest = _manifest(tmp_path)
    with pytest.raises(ValueError):  # stable form is not stampable on the dev channel
        rv.stamp("2026.12.01", manifest)
    manifest.write_text(manifest.read_text() + 'version: extra\n')
    with pytest.raises(ValueError):  # ambiguous manifest
        rv.stamp("2026.12.00-dev.2", manifest)


# --- validate ------------------------------------------------------------------------

def test_validate_accepts_and_rejects():
    rv.validate("2026.12.00-dev.2", "v2026.12.00-dev.2")  # must not raise
    with pytest.raises(ValueError):
        rv.validate("2026.12.00-dev.2", "v2026.12.01-dev.2")
    with pytest.raises(ValueError):
        rv.validate("2026.12.01", "v2026.12.01")


# --- prepare (synthetic git repositories) ----------------------------------------------

def _git(root: Path, *args: str):
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _init_repo(tmp_path: Path, name: str = "repo") -> Path:
    root = tmp_path / name
    (root / "plugins" / "loop-guard").mkdir(parents=True)
    (root / "plugins" / "loop-guard" / "plugin.yaml").write_text(MANIFEST_TEXT)
    (root / "source.py").write_text("print('unchanged')\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
          "-c", "commit.gpgsign=false", "commit", "-qm", "source")
    return root


def test_prepare_candidate_reproducible_across_checkouts(tmp_path):
    first = _init_repo(tmp_path, "first")
    second = tmp_path / "second"
    _git(tmp_path, "clone", "-q", str(first), str(second))
    base = _git(first, "rev-parse", "HEAD")
    a = rv.prepare("2026.12.00-dev.2", "2026-12-30", first)
    b = rv.prepare("2026.12.00-dev.2", "2026-12-30", second)
    assert a == b and a != base
    assert _git(first, "diff", "--name-only", base, a).splitlines() == [
        "plugins/loop-guard/plugin.yaml",
    ]
    assert 'version: "2026.12.00-dev.2"' in (first / "plugins" / "loop-guard" / "plugin.yaml").read_text()
    assert rv.prepare("2026.12.00-dev.2", "2026-12-30", first) == a  # idempotent reuse
    assert _git(first, "status", "--porcelain") == ""


def test_prepare_identity_and_timestamp(tmp_path):
    root = _init_repo(tmp_path)
    base_ct = _git(root, "show", "-s", "--format=%ct", "HEAD")
    candidate = rv.prepare("2026.12.00-dev.2", "2026-12-30", root)
    fmt = _git(root, "show", "-s", "--format=%an|%ae|%cn|%ce|%ad|%cd",
               "--date=format:%s", candidate)
    assert fmt == (
        "github-actions[bot]|41898282+github-actions[bot]@users.noreply.github.com|"
        f"github-actions[bot]|41898282+github-actions[bot]@users.noreply.github.com|"
        f"{base_ct}|{base_ct}"
    )


def test_prepare_rejects_dirty_checkout(tmp_path):
    root = _init_repo(tmp_path)
    (root / "stray.txt").write_text("x\n")
    with pytest.raises(ValueError):
        rv.prepare("2026.12.00-dev.2", "2026-12-30", root)


# --- CLI -------------------------------------------------------------------------------

def _run(*args: str, stdin: str = "") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), *args], check=False, input=stdin,
        capture_output=True, text=True,
    )


def test_cli_resolve_and_auto_plan(tmp_path):
    proc = _run("resolve", "--month", "2026.12", stdin="v2026.12.00\n")
    assert proc.returncode == 0 and proc.stdout.strip() == "v2026.12.01-dev.1"
    manifest = _manifest(tmp_path, "2026.12.00-dev.1")
    refs = tmp_path / "refs"
    refs.write_text(f"{'a' * 40}\trefs/tags/v2026.12.00-dev.1\n")
    proc = _run("auto-plan", "--refs-file", str(refs), "--sha", "b" * 40,
                "--date", "2026-12-30", "--manifest", str(manifest))
    assert proc.returncode == 0 and proc.stdout.strip() == "v2026.12.00-dev.2"


def test_cli_exit_codes(tmp_path):
    assert _run("validate", "--version", "2026.12.00-dev.1",
                "--tag", "v2026.12.00-dev.1").returncode == 0
    assert _run("validate", "--version", "2026.12.00-dev.1",
                "--tag", "v2026.12.01-dev.1").returncode == 2
    assert _run("bogus").returncode != 0
    assert _run().returncode != 0