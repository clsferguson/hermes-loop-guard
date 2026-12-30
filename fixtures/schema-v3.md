# Loop Guard fixture schema v3 (Phase 2A preparation) — prefix-only inputs

Supersedes `fixtures/schema-v2.md` for the NEXT blinded evaluation. The v2
fixture (`fixtures/synthetic/`) is **preserved unchanged** (digests pinned in
`fixtures/synthetic/MANIFEST.json` and `docs/provenance.md`); v3 lives in
`fixtures/v3/` with its own manifest.

## 1. Why v3

Coordinator findings against v2 (Quinn N-2 is not just wording):

* v2 has **9** families, not 7, and `retry_family` + `denial_spread` each span
  BOTH splits — the earlier v2 "family separation" claim was
  wrong for those two families.
* v2 labels are **visible** in the tracked fixture, so the v2 holdout is
  regression/dev only, never a true blind holdout.
* v2 lacked the variants Phase 2B needs: successful irrelevant writes after
  denials, legitimate long builds/approvals, varied targets, interleaved
  owners/children, requeue/compaction, and terminal rejection vs accepted
  transition.

## 2. Prefix-only input contract

* Every episode input is a **strict observed prefix**: the event stream ends at
  or after the decision point; **no future events** appear in inputs.
* **Expected labels, trigger seqs, action classes and rationale live only in
  `expected.json`** — separated from inputs, never embedded as event fields.
* No `detector`, `action`, `expected`, `progress`, `verdict`, `label`,
  `t_abs`, `notes` keys in `events.json` (same leakage rules as v2, re-checked
  by `tests/test_fixture_schema.py`).
* Grouping is by **independent episode/variant family**; the same family may
  appear in at most one split per episode id, and v3 records split overlap
  explicitly where it exists.
* **Blinded holdout creation/freezing is Vera's gate** (review section below):
  v3 holdout labels are currently visible, so treat the v3 holdout as
  regression/dev only until it is frozen without tuning against it.

## 3. Files

| File | Split | Content |
|---|---|---|
| `fixtures/v3/events.json` | both | Blind prefix-only inputs (8 episodes) |
| `fixtures/v3/expected.json` | both | Answers: label, expected first-trigger seq, action class, rationale |
| `fixtures/v3/MANIFEST.json` | — | SHA-256 + bytes per file, generator, schema version, limitations |

## 4. Event schema (identical to v2)

```
episode: { episode_id, split, family, note, events: [event, ...] }
event: {
  seq: int, t_offset_s: number,
  kind: "tool_call"|"board_call"|"liveness"|"boundary"|"result",
  tool: str, target_alias: str, args_variant: int,
  result_category: "ok"|"error"|"denied"|"rejected"|"pending"|"timeout"|"unknown",
  identity: { profile, session, turn, run, worker, role: "owner"|"child"|"system" },
  observed: str
}
```

## 5. v3 episode inventory (families)

| Episode | Split | Family | Variant exercised |
|---|---|---|---|
| `cal-post-denial-irrelevant-writes` | calibration | `post_denial_irrelevant_writes` | successful IRRELEVANT writes to other targets after denials (long variant) |
| `cal-legitimate-long-build` | calibration | `legitimate_waits` | legitimate long build + approval waits resolving with success |
| `cal-varied-targets-spread` | calibration | `varied_targets` | denials spread across three distinct target aliases |
| `cal-interleaved-owner-child` | calibration | `interleaved_owners` | owner progresses while a child loops; per-identity correlation |
| `cal-requeue-compaction` | calibration | `requeue_compaction` | requeue + compaction boundary starts a new run identity |
| `hold-terminal-rejection-vs-accept` | holdout | `terminal_transition` | rejected terminal calls vs an accepted park transition |
| `hold-denial-spread-equivalent` | holdout | `denial_spread` | equivalent remote/local targets, varying arguments |
| `hold-weak-activity-only` | holdout | `weak_activity` | heartbeats only; no anchors |

No measured production detection latency is claimed from these fixtures.