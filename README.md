# Hermes Loop Guard

An original, opt-in observation foundation for Hermes Agent workers, distributed under the MIT license.

## Maturity

This development preview is **observe-only**. It records sanitized, bounded, ownership-scoped events. Default disabled; when enabled it does not veto or initiate intervention. The detector, model decision adapter, and intervention policy are future work, not features of this preview.

## Development

Set `HERMES_SRC` to a compatible local Hermes checkout for runtime integration tests. Without it, only source-independent synthetic tests run, and runtime-dependent tests are skipped.

    python -m venv .venv-test
    .venv-test/bin/pip install pytest ruamel.yaml pydantic requests httpx
    make test HERMES_SRC=/path/to/hermes-agent

The test harness uses disposable state, synthetic fixtures and a fake provider. Its Python network guard is not a system sandbox. Do not run against production state or private evaluation deposits.

See `docs/compatibility-matrix.md`, `docs/isolation.md` and `ATTRIBUTION.md`.

## Releases

Development versions use YYYY.MM.NN-dev.N and stable versions YYYY.MM.NN. Dev releases are stamped automatically by CI: each qualifying dev push (or approved dispatch) publishes the next unused dev prerelease tag and archives the exact stamped candidate, so no manual version bump is needed per cycle; an unchanged retry reuses its existing tag. Development releases are prereleases; stable promotion requires review of the exact main commit and an explicit release workflow dispatch. No production installation or deployment is performed by CI.
