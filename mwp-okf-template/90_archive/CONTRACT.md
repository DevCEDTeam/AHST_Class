# CONTRACT — 90_archive (Archive)

## PURPOSE

Preserve an immutable record of the released work: the packet, its evidence chain and all review decisions.

## AUTHORIZED INPUTS

- The work request and supporting material placed in `inputs/`.
- Approved outputs of `70_release/outputs/` (verbatim, unmodified).
- OKF knowledge documents in this stage's `knowledge/` and the
  repository-level `knowledge/` directory.
- Nothing else. Materials not listed here are out of contract.

## REQUIRED OUTPUTS

- An archive manifest (outputs/archive_manifest.md) hashing every archived file. Archived content is never edited.
- All supporting evidence in `evidence/`.

## ACCEPTANCE TESTS

- `python scripts/validate_workspace.py --stage 90_archive` (run from the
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

Not applicable; archived records are corrected only by a new workflow run.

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
