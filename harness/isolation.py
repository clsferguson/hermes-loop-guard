"""Isolated runtime harness: temporary HERMES_HOME, allowlisted env, owned PIDs.

Isolation contract (proven by ``tests/test_isolation.py``):

1. A fresh temporary ``HERMES_HOME`` holding its own ``plugins/`` tree, state
   dir and workdir — never the production ``~/.hermes``. ``HOME``, ``HERMES_HOME``
   and every ``XDG_*`` directory are repointed into the temp root.
2. **Strict allowlist** inherited environment: only ``ALLOWED_INHERIT`` names
   survive (plus harness-owned ``LOOP_GUARD_*``); everything else — including
   secrets whose names match no denylist substring — is dropped. ``extra_env``
   overrides are validated and rejected (:class:`UnsafeOverrideError`) when they
   would reinsert a production path/config/env.
3. No gateway/dispatcher contact with the live board: the live ``kanban.db``
   path is never passed in; the isolated home owns its own (absent until
   created) state.
4. No network: :class:`NetworkGuard` makes ``socket.socket.connect``,
   ``connect_ex`` and ``socket.create_connection`` raise. This is a **narrow
   Python-level guard, not an OS sandbox** — a subprocess or a C extension
   could still reach the network.
5. No real agent inference: :mod:`harness.fake_provider` is the only model
   interface, backed by fixtures.
6. Disposable subprocesses only, with explicit owned identity (``pid`` +
   ``/proc/<pid>/stat`` field 22 starttime) and identity-verified cleanup that
   never signals an unverified or reused PID. Cleanup **reaps** (bounded
   ``waitpid``) so no zombie or daemon residue remains.

Credential hooks are disabled by this isolated setup: no ``HERMES_*``
production var and no allowlisted secret survives, so nothing in the child can
reach Vaultwarden or the live board without an explicit harness override.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_SRC = REPO_ROOT / "plugins" / "loop-guard"

# Strict allowlist: only these inherited names survive scrubbing.
ALLOWED_INHERIT = frozenset({
    "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ",
    "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED",
    "USER", "LOGNAME", "HOSTNAME", "SHELL",
})

# Harness-owned env keys set explicitly by isolated_home (never inherited).
HARNESS_ENV_KEYS = frozenset({
    "HOME", "HERMES_HOME", "HERMES_PROFILE", "LOOP_GUARD_HARNESS_TMP",
    "PYTHONPATH", "HERMES_KANBAN_DB", "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
    "XDG_STATE_HOME", "XDG_DATA_HOME",
})


class UnsafeOverrideError(ValueError):
    """An ``extra_env`` override would reinsert production state."""


def scrubbed_env(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Allowlisted copy of ``base`` (default ``os.environ``).

    Everything not in :data:`ALLOWED_INHERIT` is dropped — this is an
    allowlist, so an unnamed secret cannot leak the way a denylist could miss.
    """
    src = os.environ if base is None else base
    return {k: v for k, v in src.items() if k in ALLOWED_INHERIT}


def validate_override(key: str, value: str, tmp_root: Path) -> None:
    """Reject overrides that reinsert production paths/config/env."""
    if key in HARNESS_ENV_KEYS:
        # Harness keys may be overridden, but their values must live under tmp.
        if str(value).startswith("/") and not Path(value).is_relative_to(tmp_root):
            raise UnsafeOverrideError(
                f"override {key} points outside the isolated temp root")
        return
    if key not in ALLOWED_INHERIT:
        raise UnsafeOverrideError(
            f"override {key} is not in the strict inherit allowlist")
    if any(marker in str(value) for marker in ("/.hermes", str(REPO_ROOT))):
        raise UnsafeOverrideError(
            f"override {key} reinserts a production path")


def birth_id(pid: int) -> Optional[str]:
    """``/proc/<pid>/stat`` field 22 (starttime) — distinguishes PID reuse."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    tail = stat.rsplit(")", 1)[1].split()  # comm may contain spaces/parens
    return tail[19] if len(tail) > 19 else None


@dataclass
class OwnedProcess:
    pid: int
    birth: Optional[str]
    argv: List[str]
    finished: bool = False
    returncode: Optional[int] = None

    @property
    def verified(self) -> bool:
        """Identity proven at spawn; unverified PIDs are never signalled."""
        return self.birth is not None


class ProcessRegistry:
    """Tracks only harness-owned subprocesses; cleanup is identity-verified."""

    def __init__(self) -> None:
        self.owned: List[OwnedProcess] = []

    def spawn(self, argv: List[str], env: Dict[str, str], cwd: Path,
              timeout: float = 120.0) -> subprocess.CompletedProcess:
        proc = subprocess.Popen(argv, env=env, cwd=str(cwd),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, start_new_session=True)
        owned = OwnedProcess(pid=proc.pid, birth=birth_id(proc.pid), argv=argv)
        self.owned.append(owned)
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.terminate(owned)
            try:
                out, err = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.kill_and_reap(owned)
                out, err = ("", "")
        owned.returncode = proc.returncode
        owned.finished = proc.returncode is not None
        return subprocess.CompletedProcess(argv, proc.returncode, out, err)

    def terminate(self, owned: OwnedProcess) -> None:
        """SIGTERM only when the live PID still has the recorded birth."""
        if not owned.verified or birth_id(owned.pid) != owned.birth:
            return
        try:
            os.kill(owned.pid, 15)
        except ProcessLookupError:
            pass

    def kill_and_reap(self, owned: OwnedProcess) -> None:
        """SIGKILL an identity-verified child, then reap it (bounded)."""
        if not owned.verified or birth_id(owned.pid) != owned.birth:
            return
        try:
            os.kill(owned.pid, 9)
        except ProcessLookupError:
            pass
        self._reap(owned)

    def _reap(self, owned: OwnedProcess) -> None:
        """Bounded non-blocking waitpid so the child does not linger as zombie."""
        for _ in range(20):
            try:
                pid, status = os.waitpid(owned.pid, os.WNOHANG)
            except ChildProcessError:
                break  # not our direct child (or already reaped)
            if pid == owned.pid:
                owned.finished = True
                owned.returncode = os.waitstatus_to_exitcode(status)
                return
            import time as _time
            _time.sleep(0.01)

    def cleanup(self) -> Dict[str, Any]:
        killed: List[int] = []
        reaped: List[int] = []
        unverified: List[int] = []
        for owned in self.owned:
            if owned.finished:
                continue
            if not owned.verified:
                # Fail closed: identity unproven -> never signal, report only.
                unverified.append(owned.pid)
                continue
            if birth_id(owned.pid) != owned.birth:
                continue  # gone or reused
            try:
                os.kill(owned.pid, 9)
                killed.append(owned.pid)
            except ProcessLookupError:
                pass
            self._reap(owned)
            if owned.finished:
                reaped.append(owned.pid)
        return {"killed": killed, "reaped": reaped, "total_owned": len(self.owned),
                "unverified": unverified,
                "unreaped": [o.pid for o in self.owned
                             if not o.finished and o.verified]}


class NetworkBlocked(RuntimeError):
    pass


def _blocked_connect(self: socket.socket, *args: Any, **kw: Any) -> Any:
    raise NetworkBlocked("network disabled in isolated harness")


def _blocked_connect_ex(self: socket.socket, *args: Any, **kw: Any) -> Any:
    raise NetworkBlocked("network disabled in isolated harness")


def _blocked_create(*args: Any, **kw: Any) -> Any:
    raise NetworkBlocked("network disabled in isolated harness")


class NetworkGuard:
    """Context manager: outbound socket attempts raise NetworkBlocked.

    Narrow Python-level guard only — it patches ``connect``, ``connect_ex``
    and ``create_connection``; it is not an OS sandbox and does not cover
    subprocesses or C-level sockets.
    """

    def __enter__(self) -> "NetworkGuard":
        self._connect = socket.socket.connect
        self._connect_ex = socket.socket.connect_ex
        self._create = socket.create_connection
        socket.socket.connect = _blocked_connect  # type: ignore[assignment]
        socket.socket.connect_ex = _blocked_connect_ex  # type: ignore[assignment]
        socket.create_connection = _blocked_create  # type: ignore[assignment]
        return self

    def __exit__(self, *exc: Any) -> bool:
        socket.socket.connect = self._connect  # type: ignore[method-assign]
        socket.socket.connect_ex = self._connect_ex  # type: ignore[method-assign]
        socket.create_connection = self._create  # type: ignore[assignment]
        return False


@dataclass
class IsolatedHome:
    root: Path
    env: Dict[str, str]
    plugins_dir: Path
    state_dir: Path
    workdir: Path
    tmp: Path = field(default=None)  # type: ignore[assignment]

    def describe(self) -> Dict[str, Any]:
        live_db = os.environ.get("HERMES_KANBAN_DB", "")
        return {
            "root": str(self.root),
            "hermes_home": self.env.get("HERMES_HOME"),
            "plugins": sorted(p.name for p in self.plugins_dir.iterdir() if p.is_dir()),
            "live_kanban_db_in_env": bool(live_db)
            and self.env.get("HERMES_KANBAN_DB") == live_db,
            "secret_vars_remaining": sorted(k for k in self.env
                                            if k not in ALLOWED_INHERIT
                                            and k not in HARNESS_ENV_KEYS),
            "tenant_in_env": self.env.get("HERMES_TENANT"),
            "home_is_temp": Path(self.env.get("HOME", "")).is_relative_to(self.root),
        }


@contextmanager
def isolated_home(plugin_names: List[str] = ("loop-guard",),
                  extra_env: Optional[Dict[str, str]] = None) -> Iterator[IsolatedHome]:
    """Disposable HERMES_HOME with the named plugins installed (copied, not linked).

    ``HOME``, ``HERMES_HOME`` and all ``XDG_*`` dirs are repointed into the temp
    root; the env is allowlisted, so no production config or secret survives.
    """
    tmp = Path(tempfile.mkdtemp(prefix="loop-guard-harness-"))
    home = tmp / "hermes-home"
    plugins = home / "plugins"
    state = home / "state"
    workdir = tmp / "workdir"
    xdg_config = tmp / "xdg" / "config"
    xdg_cache = tmp / "xdg" / "cache"
    xdg_state = tmp / "xdg" / "state"
    xdg_data = tmp / "xdg" / "data"
    for d in (plugins, state, workdir, xdg_config, xdg_cache, xdg_state, xdg_data):
        d.mkdir(parents=True, exist_ok=True)

    for name in plugin_names:
        shutil.copytree(PLUGIN_SRC, plugins / name,
                        ignore=shutil.ignore_patterns("__pycache__"))

    env = scrubbed_env()
    env["HOME"] = str(home)
    env["HERMES_HOME"] = str(home)
    env["HERMES_PROFILE"] = "loop-guard-harness"
    env["HERMES_KANBAN_DB"] = str(state / "kanban.db")  # absent until created
    env["XDG_CONFIG_HOME"] = str(xdg_config)
    env["XDG_CACHE_HOME"] = str(xdg_cache)
    env["XDG_STATE_HOME"] = str(xdg_state)
    env["XDG_DATA_HOME"] = str(xdg_data)
    env["LOOP_GUARD_HARNESS_TMP"] = str(tmp)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if p)
    if extra_env:
        for key, value in extra_env.items():
            validate_override(key, value, tmp)
        env.update(extra_env)

    iso = IsolatedHome(root=tmp, env=env, plugins_dir=plugins, state_dir=state,
                       workdir=workdir, tmp=tmp)
    try:
        yield iso
    finally:
        shutil.rmtree(tmp, ignore_errors=True)