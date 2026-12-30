"""Shared test helpers: locate the installed Hermes workspace, load the plugin."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = REPO_ROOT / "plugins" / "loop-guard"


def installed_workspace() -> Optional[str]:
    """Root of the installed Hermes workspace (the code that actually runs)."""
    env = os.environ.get("HERMES_SRC")
    if env and Path(env).is_dir():
        return env
    try:
        spec = importlib.util.find_spec("hermes_cli")
        if spec and spec.origin:
            ws = Path(spec.origin).resolve().parent.parent
            if (ws / "hermes_cli" / "plugins.py").is_file():
                return str(ws)
    except Exception:
        pass
    installs = Path.home() / ".hermes" / "installs"
    for c in sorted(installs.glob("*/environments/*/workspace"), reverse=True):
        if (c / "hermes_cli" / "plugins.py").is_file():
            return str(c)
    return None


def load_plugin_module(name: str = "loop_guard_unit", plugin_dir: Optional[Path] = None):
    """Import a loop-guard ``__init__.py`` as a real package (relative imports work)."""
    pkg = Path(plugin_dir) if plugin_dir else PLUGIN_DIR
    spec = importlib.util.spec_from_file_location(
        name, pkg / "__init__.py", submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod