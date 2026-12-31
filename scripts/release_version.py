#!/usr/bin/env python3
"""CalVer development-channel version tool for the Loop Guard ci-release workflow.

Standard library only; every mode is pure and offline. The workflow composes
them with ``gh``/``git`` (see ``.github/workflows/ci-release.yml``).

The repository publishes two channels (README.md, "Releases"):

* **stable** -- ``main`` dispatch only, gated by an explicit ``approved_sha``
  and the ``stable-release`` environment. ``plugins/loop-guard/plugin.yaml``
  carries a strict ``YYYY.MM.NN`` version; this tool never rewrites it.
* **dev** -- the long-lived ``dev`` branch. Each qualifying push (or approved
  dispatch) is stamped with a CalVer development prerelease tag
  ``vYYYY.MM.NN-dev.N`` whose version string is carried verbatim (quoted) in
  ``plugin.yaml`` and published as a GitHub prerelease. There is no changelog
  in this repository; the manifest version is the single source of truth.

Sequencing is deterministic and collision-safe: ``resolve`` walks month slots
from ``NN=00`` upward, skips slots occupied by a stable ``vYYYY.MM.NN`` tag,
and within the first free slot advances above the highest published ``dev.N``
sequence (gaps are never reused). Month rollover starts a fresh ``YYYY.MM``
series. ``auto-plan`` reuses the committed version's tag when it already
targets the exact run SHA (idempotent retry); a tag that exists at a different
commit is a conflict and is never overwritten.

Modes
-----
``resolve``      next unused dev tag for ``--month`` (default: current UTC
    month) given ``--tags-file`` tags (default: stdin), one per line.
``auto-plan``    choose the dev tag for a workflow run from the committed
    manifest version, remote tag refs (``git ls-remote --refs`` output) and
    ``--sha``; prints the tag. Retry of an exactly stamped candidate reuses
    its tag; anything else resolves the next free tag.
``stamp``        rewrite the quoted ``version:`` line in the manifest
    (idempotent; preserves the file's existing quoting style).
``validate``     assert the manifest version equals the tag minus its ``v``
    prefix and both are dev CalVer. Exit 2 on mismatch.
``prepare``      stamp a deterministic metadata-only commit in a clean
    checkout (stable bot identity, base commit timestamp) and print the
    candidate SHA; reuses the base SHA when the manifest already matches.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import subprocess
import sys
from pathlib import Path

#: Dev-channel CalVer version: YYYY.MM.NN-dev.N (padded NN, nonzero dev sequence).
DEV_RE = re.compile(r"^\d{4}\.(0[1-9]|1[0-2])\.[0-9]{2}-dev\.[1-9][0-9]*$")
#: Stable-channel CalVer version: YYYY.MM.NN.
STABLE_RE = re.compile(r"^\d{4}\.(0[1-9]|1[0-2])\.[0-9]{2}$")

#: The manifest is the single source of truth for this repository's version.
MANIFEST_REL = Path("plugins/loop-guard/plugin.yaml")


def read_manifest_version(manifest: Path) -> str:
    """Read the single ``version:`` line from the manifest (quotes stripped)."""
    text = manifest.read_text()
    matches = re.findall(r"(?m)^version:\s*(.*?)\s*$", text)
    if len(matches) != 1:
        raise ValueError(f"{manifest!s}: expected exactly one 'version:' line, got {len(matches)}")
    value = matches[0]
    if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    return value


def stamp(version: str, manifest: Path) -> None:
    """Rewrite the manifest ``version:`` line to ``version`` (idempotent).

    Preserves the file's existing quoting style (this repository's manifest
    quotes its version). Raises ``ValueError`` unless ``version`` is a valid
    dev CalVer and the manifest has exactly one version line.
    """
    if not DEV_RE.fullmatch(version):
        raise ValueError(f"not a dev CalVer version: {version!r}")
    text = manifest.read_text()
    hits = [(i, line) for i, line in enumerate(text.split("\n")) if line.startswith("version:")]
    if len(hits) != 1:
        raise ValueError(f"manifest has no single version line: {manifest!s}")
    line = hits[0][1]
    value = line[len("version:"):].strip()
    was_quoted = len(value) >= 2 and value.startswith('"') and value.endswith('"')
    replacement = f'"{version}"' if was_quoted else version
    lines = text.split("\n")
    lines[hits[0][0]] = f"version: {replacement}"
    manifest.write_text("\n".join(lines))


def tag_for(version: str) -> str:
    """The padded human-facing release tag for a dev version."""
    if not DEV_RE.fullmatch(version):
        raise ValueError(f"not a dev CalVer version: {version!r}")
    return f"v{version}"


def resolve(month: str | None = None, tags: list[str] | None = None) -> str:
    """Next unused dev tag for ``month`` (default: current UTC month).

    Deterministic collision-safe sequencing: walk ``NN`` slots from ``00``
    upward; skip any slot occupied by a stable ``vYYYY.MM.NN`` tag; within the
    first free slot advance above the highest existing ``dev.N`` and return the
    next unused tag (gaps are never reused). Raises ``ValueError`` defensively
    when every probed slot is taken.
    """
    month = month or _dt.datetime.now(_dt.UTC).strftime("%Y.%m")
    if not re.fullmatch(r"\d{4}\.\d{2}", month):
        raise ValueError(f"month must be YYYY.MM: {month!r}")
    existing = {t.strip() for t in (tags or []) if t.strip()}
    for nn in range(100):  # NN slots 00..99 within the month
        slot = f"v{month}.{nn:02d}"
        if slot in existing:
            continue  # stable release occupies the slot; advance to the next NN
        prefix = f"{slot}-dev."
        published = [
            int(tag.removeprefix(prefix))
            for tag in existing
            if tag.startswith(prefix) and tag.removeprefix(prefix).isdigit()
        ]
        n = max(published, default=0) + 1
        if n < 1000:
            return f"{prefix}{n}"
        raise ValueError(f"slot {slot} exhausted dev sequence")
    raise ValueError(f"month {month} exhausted all NN slots")


def read_tag_refs(path: Path) -> dict[str, str]:
    """Parse a successful ``git ls-remote --refs`` tag query into tag -> sha.

    Fails closed (``ValueError``) on any unexpected line, non-hex sha, or
    ambiguous duplicate tag reference.
    """
    refs: dict[str, str] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"unexpected remote reference line: {line!r}")
        sha, ref = parts
        if not re.fullmatch(r"[0-9a-f]{40}", sha) or not ref.startswith("refs/tags/"):
            raise ValueError("unexpected remote tag reference")
        name = ref.removeprefix("refs/tags/")
        if not name:
            raise ValueError("empty tag name")
        if name in refs and refs[name] != sha:
            raise ValueError(f"ambiguous remote tag {name}")
        refs[name] = sha
    return refs


def auto_plan(manifest: Path, refs: dict[str, str], sha: str, date: str) -> str:
    """Keep an exact existing release on retry; otherwise pick the next free tag.

    If the committed manifest version's tag already targets ``sha`` (an
    unchanged retry), reuse that tag so no new number is consumed. Otherwise
    resolve the next unused dev tag for the ``date``'s UTC month. Raises
    ``ValueError`` on a non-dev committed version, a non-hex sha, or an empty
    month.
    """
    version = read_manifest_version(manifest)
    if not DEV_RE.fullmatch(version):
        raise ValueError(f"committed manifest version is not a dev CalVer: {version!r}")
    sha = (sha or "").strip()
    if not re.fullmatch(r"[0-9a-f]{7,40}", sha):
        raise ValueError(f"sha is not a hex git sha: {sha!r}")
    tag = tag_for(version)
    if refs.get(tag) == sha:
        return tag
    return resolve(date[:7].replace("-", "."), list(refs))


def validate(version: str, tag: str) -> None:
    """Assert the manifest version equals the tag minus its ``v`` prefix."""
    if not DEV_RE.fullmatch(version):
        raise ValueError(f"not a dev CalVer version: {version!r}")
    if tag != f"v{version}":
        raise ValueError(f"tag {tag!r} does not match version {version!r}")


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, env=env, check=True,
        capture_output=True, text=True,
    ).stdout.strip()


def prepare(version: str, date: str, root: Path) -> str:
    """Create the same metadata-only commit for each checkout of the same source.

    Stamps ``version`` into the manifest and commits deterministically (stable
    bot name + noreply address and the base commit's timestamp for BOTH author
    and committer, no gpg signing). When the manifest already matches, the base
    SHA is returned unchanged. Raises ``ValueError`` on a dirty checkout, an
    invalid version, or a post-stamp mismatch.
    """
    if not DEV_RE.fullmatch(version):
        raise ValueError(f"not a dev CalVer version: {version!r}")
    manifest = root / MANIFEST_REL
    base = _git(root, "rev-parse", "HEAD")
    if _git(root, "status", "--porcelain"):
        raise ValueError("release candidate checkout is not clean")
    if read_manifest_version(manifest) == version:
        return base
    stamp(version, manifest)
    if read_manifest_version(manifest) != version:
        raise ValueError("candidate version does not match its metadata")
    _git(root, "add", "--", str(MANIFEST_REL))
    timestamp = _git(root, "show", "-s", "--format=%ct", base)
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="github-actions[bot]",
        GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com",
        GIT_COMMITTER_NAME="github-actions[bot]",
        GIT_COMMITTER_EMAIL="41898282+github-actions[bot]@users.noreply.github.com",
        GIT_AUTHOR_DATE=f"@{timestamp} +0000",
        GIT_COMMITTER_DATE=f"@{timestamp} +0000",
    )
    _git(root, "-c", "commit.gpgsign=false", "commit", "-m", f"chore(dev): stamp {version}", env=env)
    return _git(root, "rev-parse", "HEAD")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode")

    p_resolve = sub.add_parser("resolve", help="next unused dev tag for a month")
    p_resolve.add_argument("--month", default=None, help="YYYY.MM (default: current UTC month)")
    p_resolve.add_argument("--tags-file", default=None,
                           help="file with existing tags, one per line (default: stdin)")

    p_auto = sub.add_parser("auto-plan", help="choose the dev tag for a workflow run")
    p_auto.add_argument("--refs-file", required=True, help="git ls-remote --refs tag output")
    p_auto.add_argument("--sha", required=True, help="the triggering commit sha")
    p_auto.add_argument("--date", required=True, help="UTC stamp date YYYY-MM-DD")
    p_auto.add_argument("--manifest", default=None)

    p_stamp = sub.add_parser("stamp", help="rewrite the manifest version line")
    p_stamp.add_argument("--version", required=True)
    p_stamp.add_argument("--manifest", default=None)

    p_validate = sub.add_parser("validate", help="check a version against its tag")
    p_validate.add_argument("--version", required=True)
    p_validate.add_argument("--tag", required=True)

    p_prepare = sub.add_parser("prepare", help="stamp a deterministic candidate commit")
    p_prepare.add_argument("--version", required=True)
    p_prepare.add_argument("--date", required=True)

    args = parser.parse_args(argv)
    try:
        if args.mode is None:
            parser.error("a mode is required")
        if args.mode == "resolve":
            tags = (Path(args.tags_file).read_text().splitlines() if args.tags_file
                    else sys.stdin.read().splitlines())
            print(resolve(args.month, tags))
        elif args.mode == "auto-plan":
            manifest = Path(args.manifest) if args.manifest else MANIFEST_REL
            print(auto_plan(manifest, read_tag_refs(Path(args.refs_file)), args.sha, args.date))
        elif args.mode == "stamp":
            stamp(args.version, Path(args.manifest) if args.manifest else MANIFEST_REL)
        elif args.mode == "validate":
            validate(args.version, args.tag)
        elif args.mode == "prepare":
            print(prepare(args.version, args.date, Path.cwd()))
        else:
            parser.error(f"unknown mode: {args.mode}")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())