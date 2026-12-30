#!/usr/bin/env python3
"""Run every comparative baseline over the blind fixture in an isolated env.

Usage:
    python3 -m harness.run_baseline --hermes-src <installed-workspace-root> \
        [--events fixtures/synthetic/events.json] \
        [--expected fixtures/synthetic/expected.json] \
        [--out .harness-tmp/baseline-results.json]

Writes a deterministic JSON results document (schema in harness/baselines.py)
and prints aggregate metrics. No network, no provider spend, no live board.

Exit status: 0 when every baseline completed for every episode; 1 when any
baseline errored (the failing identities are listed in ``results["errors"]``
and printed). Flags ``--events``/``--expected`` are honored (Phase 1 ignored
them); an unreadable or malformed flag path is an error, not a silent default.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness.baselines import load_expected, load_fixture, run_all  # noqa: E402
from harness.isolation import NetworkGuard  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hermes-src", default=None,
                    help="installed Hermes workspace root (for the native baseline)")
    ap.add_argument("--events", default=None,
                    help="blind events fixture (default: fixtures/synthetic/events.json)")
    ap.add_argument("--expected", default=None,
                    help="answer key fixture (default: fixtures/synthetic/expected.json)")
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "evidence" / "baseline-results.json"))
    args = ap.parse_args(argv)

    try:
        fixture = load_fixture(args.events) if args.events else load_fixture()
        expected = load_expected(args.expected) if args.expected else load_expected()
    except (OSError, ValueError) as exc:
        print(json.dumps({"fatal": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1

    with NetworkGuard():
        results = run_all(fixture, expected, hermes_src=args.hermes_src)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")

    errors = results.get("errors", [])
    print(json.dumps({"fixture_id": results["fixture_id"], "episodes": results["episodes"],
                      "metrics": results["metrics"], "errors": errors,
                      "written": str(out)}, indent=2, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())