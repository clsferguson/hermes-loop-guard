# Attribution and license boundary

This repository is an **original** implementation under the MIT license (`LICENSE`).
It deliberately copies **no code** from the four candidate projects studied during
research. Those projects are cited as *ideas and measurements only*; every
design decision they informed is re-derived from the pinned Hermes source in
`docs/compatibility-matrix.md`.

| Candidate | Pin (main HEAD at research time) | License | What was taken |
|---|---|---|---|
| `theopitori/hermeskill` | `5e7137e99dd6f5c4a91a877bdb4fccd14b8a9f57` | MIT | Idea: graduated steer-before-kill; fail-open check pattern. |
| `sharenganeye/antiloop-watchdog` | `7d44497768b476d4e79aed92f2fd41bd8b7fa1c9` | MIT | Idea: epoch bump on a novel state-changing write; multi-signal stagnation scoring. |
| `fred0m/attractor-escape` | `dcd2ba223299a4414b8ed169c6ed607c77320832` | MIT | Idea: per-(tool, error-signature) window with success reset; required-argument precheck. |
| `Podwarden/saandal` | `d6c060d1b04e93da96323339692f63a39d9015d2` | **AGPL-3.0-or-later** (archived) | Idea only: model-strength tier gating. **No code reuse** — the AGPL network clause would contaminate a permissive candidate. |

Hermes-native concepts referenced (not copied) come from the pinned installed
core `064c0c9df2d1df27a813b5978bcd11fd757dcb2d`: `agent/tool_guardrails.py`
(per-turn loop guardrails), `hermes_cli/plugins*.py` (hook delivery, timeout
disposition, `pre_tool_call` precedence) and `hermes_cli/kanban*.py` (worker
lifecycle hooks, claim/reclaim semantics).

Private research artifacts and historical evidence are not included in this public repository.