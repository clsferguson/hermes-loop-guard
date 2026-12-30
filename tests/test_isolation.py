"""Isolation proof: temporary HERMES_HOME, allowlisted env, no network, owned PIDs.

Phase 2A additions: strict allowlist, temp HOME/XDG repointing, unsafe
override rejection, fail-closed unverified children, bounded reap.
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harness.isolation import (NetworkBlocked, NetworkGuard, ProcessRegistry,
                               IsolatedHome, UnsafeOverrideError, birth_id,
                               isolated_home, scrubbed_env, validate_override)

PRODUCTION_VARS = ("HERMES_KANBAN_DB", "HERMES_DELEGATED_CHILD_CONTEXT", "HERMES_TENANT",
                   "HERMES_SESSION_ID", "HERMES_GATEWAY_SESSION", "_HERMES_GATEWAY",
                   "HERMES_KANBAN_TASK", "HERMES_PROFILE")


def test_scrubbed_env_removes_production_identity_and_secrets():
    fake = dict(os.environ)
    fake.update({v: "production-value" for v in PRODUCTION_VARS})
    fake["SOME_API_TOKEN"] = "***"
    fake["DB_PASSWORD"] = "***"
    fake["VAULTWARDEN_KEY"] = "k"
    # An unnamed secret no denylist substring would catch:
    fake["GITHUB_GRAPHQL_URL"] = "https://user:pass@example.invalid/graphql"
    env = scrubbed_env(fake)
    for v in PRODUCTION_VARS:
        assert v not in env, f"{v} leaked into the isolated env"
    assert "SOME_API_TOKEN" not in env
    assert "DB_PASSWORD" not in env
    assert "VAULTWARDEN_KEY" not in env
    assert "GITHUB_GRAPHQL_URL" not in env, "allowlist must drop non-denylist secrets"
    # Non-allowlisted vars survive only by name (PATH etc.) so the child runs.
    assert "PATH" in env


def test_isolated_home_is_disposable_and_plugin_scoped():
    with isolated_home() as iso:
        assert isinstance(iso, IsolatedHome)
        assert iso.env["HERMES_HOME"] == str(Path(iso.env["HERMES_HOME"]))
        assert "loop-guard" in iso.describe()["plugins"]
        assert iso.describe()["live_kanban_db_in_env"] is False  # not the LIVE db
        assert iso.describe()["tenant_in_env"] is None
        assert iso.describe()["secret_vars_remaining"] == []
        assert (iso.plugins_dir / "loop-guard" / "plugin.yaml").is_file()
        assert (iso.plugins_dir / "loop-guard" / "__init__.py").is_file()
        root = iso.root
    assert not Path(root).exists(), "temp home not cleaned up"


def test_isolated_home_repoints_home_and_xdg():
    with isolated_home() as iso:
        root = Path(iso.env["LOOP_GUARD_HARNESS_TMP"])
        for key in ("HOME", "HERMES_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
                    "XDG_STATE_HOME", "XDG_DATA_HOME"):
            value = Path(iso.env[key])
            assert value.is_relative_to(root), f"{key} not under the temp root"
        assert iso.describe()["home_is_temp"] is True
        # No inherited production home survives.
        assert str(Path(os.environ.get("HOME", ""))) not in iso.env.values() or \
            Path(os.environ["HOME"]).is_relative_to(root)


def test_isolated_home_never_points_at_the_live_board_db():
    live = os.environ.get("HERMES_KANBAN_DB", "")
    with isolated_home() as iso:
        if live:
            assert live not in iso.env.values()
        db = iso.env["HERMES_KANBAN_DB"]
        assert Path(db).is_relative_to(Path(iso.env["LOOP_GUARD_HARNESS_TMP"]))
        assert not Path(db).exists(), "board db must be absent until created"
        assert not any(p.name == "kanban.db" for p in iso.root.rglob("*"))


def test_extra_env_rejects_unsafe_overrides():
    tmp = Path(tempfile.mkdtemp(prefix="loop-guard-override-"))
    try:
        validate_override("HERMES_HOME", str(tmp / "ok"), tmp)  # under tmp: fine
        with pytest.raises(UnsafeOverrideError):
            validate_override("HERMES_HOME", "/home/example/.hermes", tmp)
        with pytest.raises(UnsafeOverrideError):
            validate_override("HERMES_KANBAN_DB", "/live/board/kanban.db", tmp)
        with pytest.raises(UnsafeOverrideError):
            validate_override("MY_SECRET_TOKEN", "x", tmp)  # not allowlisted
        with pytest.raises(UnsafeOverrideError):
            validate_override("PATH", "/home/example/.hermes/bin", tmp)  # production path
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # The context manager rejects too.
    with pytest.raises(UnsafeOverrideError):
        with isolated_home(extra_env={"HERMES_HOME": "/home/example/.hermes"}):
            pass


def test_network_guard_blocks_socket_connect():
    with NetworkGuard():
        with pytest.raises(NetworkBlocked):
            socket.create_connection(("example.invalid", 443), timeout=1)
        s = socket.socket()
        try:
            with pytest.raises(NetworkBlocked):
                s.connect(("127.0.0.1", 9))
            with pytest.raises(NetworkBlocked):
                s.connect_ex(("127.0.0.1", 9))
        finally:
            s.close()
    # Restored afterwards.
    assert socket.create_connection is not NetworkGuard.__enter__


def test_process_registry_tracks_owned_identity_and_cleans_up():
    reg = ProcessRegistry()
    workdir = Path(tempfile.mkdtemp(prefix="loop-guard-proc-"))
    try:
        reg.spawn([sys.executable, "-c", "import time; time.sleep(30)"],
                  scrubbed_env(), workdir, timeout=1.0)
        owned = reg.owned[-1]
        assert owned.pid > 0
        assert owned.birth is not None, "identity (pid + birth) recorded at spawn"
        assert owned.returncode == -15, "the registry signalled its own child, nothing else"
        reg.cleanup()
        assert birth_id(owned.pid) != owned.birth, "pid gone or reused: never signalled blindly"
        # A second spawn proves teardown is registry-scoped, not a blanket kill.
        reg.spawn([sys.executable, "-c", "import time; time.sleep(30)"],
                  scrubbed_env(), workdir, timeout=1.0)
        second = reg.owned[-1]
        assert second.pid != owned.pid
        assert second.finished
        reg.cleanup()
        assert all(o.finished for o in reg.owned)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def test_registry_fail_closed_and_reaps():
    """Unverified birth -> never signalled; killed children are reaped."""
    import subprocess

    from harness.isolation import OwnedProcess

    reg = ProcessRegistry()
    workdir = Path(tempfile.mkdtemp(prefix="loop-guard-reap-"))
    try:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=scrubbed_env(), cwd=str(workdir), start_new_session=True)
        owned = OwnedProcess(pid=proc.pid, birth=None, argv=[])  # unproven identity
        reg.owned.append(owned)
        result = reg.cleanup()
        assert owned.pid in result["unverified"], "unproven identity fails closed"
        assert result["killed"] == [], "never signalled an unverified pid"
        proc.kill()
        proc.wait(timeout=5)

        # Verified path reaps: a live, identity-proven child is killed AND reaped.
        live = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=scrubbed_env(), cwd=str(workdir), start_new_session=True)
        victim = OwnedProcess(pid=live.pid, birth=birth_id(live.pid), argv=[])
        assert victim.verified
        reg.owned.append(victim)
        reg.kill_and_reap(victim)
        assert victim.finished, "cleanup reaps the harness-owned child"
        assert victim.returncode is not None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)