# CONTRACT — 60_human_review (Human Review)

## PURPOSE

The human gate. A named reviewer examines the validated draft and its evidence and records an explicit decision.

## AUTHORIZED INPUTS

- The work request and supporting material placed in `inputs/`.
- Approved outputs of `50_validation/outputs/` (verbatim, unmodified).
- OKF knowledge documents in this stage's `knowledge/` and the
  repository-level `knowledge/` directory.
- Nothing else. Materials not listed here are out of contract.

## REQUIRED OUTPUTS

- A signed review decision (reviews/decision.md) stating APPROVED or REJECTED, the reviewer's name and the date.
- All supporting evidence in `evidence/`.

## ACCEPTANCE TESTS

- `python scripts/validate_workspace.py --stage 60_human_review` (run from the
  template root) exits 0: required files exist and `STATUS.md` carries a
  valid state.
- Every required output named above exists in `outputs/` and is referenced
  from `STATUS.md`.
- Every output is traceable to an authorized input via `evidence/`.

## HUMAN GATE

The reviewer named in `00_intake/outputs/intake_record.md` (or a delegate
recorded in `reviews/`) is the only party authorized to approve progression
to the next stage. A machine validation result is not equivalent to human
release approval.

## FAILURE ROUTE

The stage named in the reviewer's rejection note (typically 40_drafting or 30_analysis).

## PROHIBITED ACTIONS

- Writing outside this stage directory.
- Modifying prior-stage artifacts or review records.
- Advancing state without a recorded human decision in `reviews/`.
- Representing this folder structure as the runtime control plane for any
  real-time, concurrent or safety-critical system.

## EVIDENCE REQUIREMENTS

- Provenance for every input used (origin, date, hash where appropriate).
- Logs or command records for every deterministic script executed.
- Citations linking each output claim to its supporting input.

## COMPLETION MARKER

Machine-readable: `state: RELEASED_TO_NEXT_STAGE` in the YAML frontmatter of
`STATUS.md`.
Human-readable: an approval note in `reviews/` naming the reviewer, the
decision and the date.
