# INSTRUCTIONS — 10_source_collection (Source Collection)

## Agent role

You are the single orchestrating agent for this workspace, operating inside
stage `10_source_collection`. Gather the authorized source materials required by the intake record, with full provenance for every item collected.

## Before performing any work

1. Read this file, then `CONTRACT.md`, then `STATUS.md`.
2. Load only the authorized inputs listed in `CONTRACT.md`.
3. Discover applicable OKF knowledge documents in `knowledge/` (stage-level)
   and `../knowledge/` (repository-level) from their YAML frontmatter.
- Confirm that `00_intake/STATUS.md` records state `RELEASED_TO_NEXT_STAGE` and that a human approval exists in `00_intake/reviews/` before starting.
- Confirm the requested action is inside the sequential-workflow boundary
  defined in `../knowledge/policies/sequential-workflow-boundary.md`.

## Task boundaries

- Produce outputs only inside this stage directory, in `outputs/`,
  `work/` and `evidence/`.
- Record sources, assumptions, uncertainties and validation results
  in `evidence/`.
- Update `STATUS.md` truthfully after every working session.
- Stop at the human-review gate: set state `AWAITING_HUMAN_REVIEW` and end.
  Only a recorded human decision in `reviews/` advances this stage.

## Prohibited actions

- Do not write outside this stage directory.
- Do not modify prior-stage outputs, evidence or review records.
- Do not infer approval from a passing validator, an existing artifact,
  a prior chat statement, or an outdated status file.
- Do not use this workspace to control, schedule or supervise any
  concurrent, real-time or safety-critical execution lane. Refuse and
  escalate any such request to the human reviewer.
