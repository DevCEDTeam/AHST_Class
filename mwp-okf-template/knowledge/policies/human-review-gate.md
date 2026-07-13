---
type: policy
title: Human Review Gate
description: Defines what constitutes approval to advance a workflow stage.
resource: internal://governance/human-review-gate
tags:
  - mwp
  - human-review
  - approval
  - governance
timestamp: 2026-07-13T00:00:00Z
---

# Human Review Gate

A stage advances only when a human decision is recorded in that stage's
`reviews/` directory and summarized in its `STATUS.md`.

Approval is never inferred from: a successful model response, a passing
validator, an artifact merely existing, a prior chat statement saying
"done", an outdated status file, or a social-media summary of the
methodology.

A machine validation result is evidence for the reviewer. It is not
equivalent to human release approval.

The authoritative workflow state is recoverable from the workspace itself —
`STATUS.md` files, contracts, approved outputs, review records, provenance,
validation evidence, timestamps and hashes — never from chat history.
