# 50_validation — Validation

Run the deterministic acceptance tests defined by the intake record and this contract. Machine validation is evidence, not approval.

Prior stage: `40_drafting/` — its approved outputs are the only prior-stage inputs allowed here.
Next stage: `60_human_review/` — reached only after the completion criteria in `CONTRACT.md` are met.

## Files in this stage

| File | Role |
| --- | --- |
| `README.md` | Human-readable explanation of the stage (this file). |
| `INSTRUCTIONS.md` | Agent role, task boundaries and prohibited actions. |
| `CONTRACT.md` | Required inputs, required outputs, validation rules and completion criteria. |
| `STATUS.md` | Current procedural state, reviewer decision and unresolved issues. |

## Directories in this stage

| Directory | Role |
| --- | --- |
| `inputs/` | Immutable or controlled source materials authorized for this stage. |
| `knowledge/` | OKF-compatible knowledge documents relevant to this stage. |
| `work/` | Temporary calculations, notes and intermediate artifacts. Never cited as evidence. |
| `outputs/` | Stage deliverables that satisfy CONTRACT.md. |
| `evidence/` | Source records, logs, hashes and validation reports accompanying the outputs. |
| `scripts/` | Deterministic tools used by this stage. |
| `reviews/` | Human comments, approvals, rejections and requested corrections. |

## Procedural-state rule

Chat history is not the authoritative workflow state. The authoritative state
of this stage is recoverable from `STATUS.md`, `CONTRACT.md`, the contents of
`outputs/`, `evidence/` and `reviews/`, and nothing else.
