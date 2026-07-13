# MWP / ICM + OKF Workspace Template

A repository template that organizes a sequential, human-reviewed agent
workflow using filesystem structure (MWP / ICM) and packages reusable
knowledge as portable Markdown documents with structured metadata (OKF).

## Canonical statement

> MWP / ICM uses filesystem structure, Markdown context, stage contracts,
> local scripts and human review to replace portions of framework-level
> orchestration in sequential workflows. A reasoning agent still performs the
> contextual work. OKF may complement that architecture by packaging curated
> knowledge as portable Markdown documents with structured metadata. Neither
> approach replaces the executable controls required for concurrent,
> real-time or safety-critical systems.

## The two layers, kept distinct

| Layer | Question it answers | What it does NOT do |
| --- | --- | --- |
| **MWP / ICM** (workflow orchestration) | HOW a sequential agent workflow is organized and advanced. | It does not package or standardize knowledge content. |
| **OKF** (portable knowledge representation) | HOW curated knowledge is packaged so humans, tools and different AI agents can read and exchange it. | It does not orchestrate stages, enforce review gates, execute tools, schedule agents or control live processes. |

They may be combined — as this template does — but neither requires the
other, and neither is evidence that the other is correct.

## Repository layout

```
00_intake/              Receive and register the work request
10_source_collection/   Gather authorized sources with provenance
20_normalization/       Convert sources to consistent formats
30_analysis/            Produce cited findings
40_drafting/            Produce the draft deliverable
50_validation/          Run deterministic acceptance tests
60_human_review/        Human gate: recorded approval or rejection
70_release/             Assemble and publish the approved packet
90_archive/             Immutable record of released work
knowledge/              Repository-level OKF knowledge bundle
scripts/                Deterministic workspace tooling
ARCHITECTURE.md         Scope, boundaries and governance rules
```

Every numbered stage contains `README.md`, `INSTRUCTIONS.md`, `CONTRACT.md`
and `STATUS.md`, plus `inputs/`, `knowledge/`, `work/`, `outputs/`,
`evidence/`, `scripts/` and `reviews/`.

## How the workflow advances

1. The agent identifies the current numbered stage from the `STATUS.md`
   files (never from chat history).
2. It reads that stage's `INSTRUCTIONS.md`, `CONTRACT.md` and `STATUS.md`,
   loads only the authorized inputs, and discovers applicable OKF knowledge
   documents from their YAML frontmatter.
3. It produces outputs only in the authorized stage directory and records
   sources, assumptions, uncertainties and validation results in `evidence/`.
4. It stops at the human-review gate. Only a decision recorded in the
   stage's `reviews/` directory advances the workflow. A machine validation
   result is not equivalent to human release approval.

Run the deterministic structure check at any time:

```
python scripts/validate_workspace.py            # all stages
python scripts/validate_workspace.py --stage 30_analysis
```

A passing validator confirms structure and state hygiene only — it does not
authorize release.

## Scope boundary

This workspace governs work that is sequential, file-centered, stage-based,
auditable, interruptible and suitable for explicit human review between
steps — e.g. document production, audit staging, evidence organization,
regulatory filing preparation, research synthesis and release-packet
assembly.

It does **not** govern concurrent or latency-sensitive execution lanes:
real-time market-data processing, order routing, position monitoring, live
risk controls, low-latency alerting, emergency shutdown logic or any
time-critical supervision. Those remain controlled by executable framework
code, runtime services, schedulers, state machines, queues, locks,
monitoring systems and safety guards. A folder here may hold documentation
and evidence *about* a real-time system, but this folder structure is never
the runtime control plane for one. See `ARCHITECTURE.md`.

## Sources

- Van Clief & McDermott, "Interpretable Context Methodology: Folder
  Structure as Agent Architecture" — https://arxiv.org/abs/2603.16021
  ([PDF](https://arxiv.org/pdf/2603.16021))
- Open Knowledge Format (OKF) v0.1 introduction —
  https://cloud.google.com/blog/products/data-analytics/how-the-open-knowledge-format-can-improve-data-sharing

The MWP / ICM paper is an engineering-methodology argument for a class of
workflows, not a mathematical proof, not a universal architecture, and not
evidence that agents or multi-agent systems are unnecessary. OKF is a
separate specification, not independent corroboration of MWP. Popular-media
restatements of either are secondary material, not additional evidence.
