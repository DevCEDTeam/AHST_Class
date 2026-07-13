# Architecture and Governance

This document defines what this workspace is, what it is not, and the rules
that keep the two from being confused.

## 1. Core architectural distinction

MWP / ICM and OKF solve related but different problems:

- **MWP / ICM** defines HOW a sequential agent workflow is organized and
  advanced. It is the workflow orchestration layer.
- **OKF** defines HOW curated knowledge is packaged so that humans, tools
  and different AI agents can read and exchange it consistently. It is the
  portable knowledge representation layer.

They are not identical systems, not independent proofs of the same
proposition, and not interchangeable standards. They may be combined, but
neither source establishes that the other is required.

## 2. The claim, as the MWP / ICM source establishes it

The Model Workspace Protocol replaces framework-level orchestration — not
the agent itself — with filesystem structure. Its control surfaces are:

1. Numbered folders representing workflow stages.
2. Markdown files carrying prompts, instructions and context.
3. Defined contracts governing the inputs and outputs of each stage.
4. Local scripts performing deterministic or mechanical work.
5. Human review gates controlling progression between stages.
6. One orchestrating agent reading the appropriate files at the
   appropriate time.

The source's central formulation:

> "One agent, reading the right files at the right moment, does the work
> that would otherwise require a multi-agent framework."

Interpret this precisely: the agent remains; AI reasoning remains; tools and
scripts remain; human review remains. The filesystem hierarchy displaces
*some coordination responsibilities* that would otherwise live inside a
multi-agent orchestration framework. The paper does not establish that all
agent frameworks are unnecessary or that every multi-agent design should be
replaced.

## 3. Combined MWP / ICM + OKF model

When the two are intentionally combined, responsibilities divide as:

| Concern | Owner |
| --- | --- |
| WHERE the workflow is currently operating | MWP |
| WHICH stage instructions the agent must read | MWP |
| WHAT inputs are required before work begins | MWP |
| WHAT output contract must be satisfied | MWP |
| WHEN human review is required | MWP |
| HOW reusable knowledge is described and packaged | OKF |
| Metadata for locating, filtering and interpreting documents | OKF |
| Moving knowledge bundles between repositories and tools | OKF |

The resulting scoped architecture:

- Filesystem structure = procedural control.
- Stage contracts = transition control.
- Markdown instructions = operational context.
- YAML frontmatter = structured knowledge metadata.
- OKF bundles = portable curated knowledge.
- Local scripts = deterministic execution.
- One agent = contextual reasoning and tool selection.
- Human reviewer = authorization, correction and final acceptance.

## 4. Stage contract requirements

Every stage `CONTRACT.md` identifies: PURPOSE, AUTHORIZED INPUTS, REQUIRED
OUTPUTS, ACCEPTANCE TESTS, HUMAN GATE, FAILURE ROUTE, PROHIBITED ACTIONS,
EVIDENCE REQUIREMENTS and COMPLETION MARKER.

## 5. Procedural-state rule

Chat history is not the authoritative workflow state. The authoritative
state must be recoverable from the workspace itself: `STATUS.md` files,
stage contracts, approved outputs, review records, source provenance,
validation evidence, timestamps, and file hashes where appropriate.

The agent must not infer approval from: a successful model response, a
validator passing, an artifact merely existing, a prior chat statement
saying "done", an outdated status file, or a social-media summary of the
methodology. A machine validation result is not equivalent to human release
approval.

## 6. Scope boundary — permanent

MWP / ICM governance applies only to workflows that are substantially
sequential, file-centered, stage-based, auditable, interruptible and
suitable for explicit human review between steps.

In scope (examples): document-production pipelines, audit staging, evidence
organization, regulatory filing preparation, legal-document drafting,
research synthesis, technical-documentation preparation, publication
review, release-packet assembly.

Excluded (permanently): real-time market-data processing, order-routing
logic, position monitoring, live risk controls, concurrent event consumers,
low-latency alerts, emergency shutdown logic, time-critical API
supervision, and the 07:00–08:25 PDT live-trading window governed by
ScriptBoundaryGuard. These remain controlled by executable framework code,
runtime services, schedulers, state machines, queues, locks, monitoring
systems and safety guards.

A folder may contain documentation and evidence concerning a real-time
system, but the folder structure must not be represented as the runtime
control plane for that system.

## 7. Hybrid-architecture rule

Use folder orchestration where work is sequential and reviewable. Use
executable orchestration where work is concurrent, event-driven,
time-sensitive or safety-critical. The permitted hybrid:

1. Real-time framework code performs live execution.
2. Runtime services write logs, reports and immutable evidence.
3. MWP stages collect and review those artifacts after execution.
4. OKF packages reusable operational knowledge, policies and documentation.
5. Human reviewers approve subsequent filing, audit, deployment or policy
   actions.

The documentation architecture must never bypass, weaken or impersonate the
runtime safety architecture.

## 8. Corroboration and source-independence rule

Popular-audience restatements (whiteboard reels, social media) of the
MWP / ICM thesis are secondary material, not independent research sources.
View counts, likes, comments, saves and shares do not increase confidence
in the technical claim. OKF is not independent corroboration that MWP is
correct; it is a separate specification. Relatedness is not evidentiary
independence — shared use of directories, Markdown, filesystem conventions
or human-readable documents proves nothing. Confidence adjustments require
genuinely independent evidence, implementation results, comparative
evaluation or reproducible testing.

## 9. Escalation triggers

Flag and correct any draft in this workspace containing unqualified claims
such as: "MWP replaces agents", "Folders eliminate agents", "MWP replaces
all orchestration", "MWP proves this mathematically", "MWP is a universal
architecture", "OKF and MWP are the same standard", "OKF proves MWP", "The
reel independently validates the paper", "The sources say the same thing
from two directions", "This is a unified proven thesis", "Human review is
optional", "A validator pass authorizes release", "The folder hierarchy
controls live trading".

Replace such language with a scoped statement identifying: the workflow
class, the displaced framework responsibility, the remaining agent, the
remaining runtime controls, the human approval requirement, and the
distinction between workflow orchestration and knowledge representation.

## 10. Agent execution directive

Before performing work, the agent must:

1. Identify the current numbered stage.
2. Read that stage's `INSTRUCTIONS.md`.
3. Read that stage's `CONTRACT.md`.
4. Read `STATUS.md`.
5. Load only the relevant authorized inputs.
6. Discover applicable OKF knowledge documents from their metadata.
7. Confirm that required prior-stage approvals exist.
8. Confirm the requested action is inside the sequential-workflow boundary.
9. Refuse or escalate any attempt to control an excluded live-execution
   lane.
10. Produce outputs only in the authorized stage directory.
11. Record sources, assumptions, uncertainties and validation results.
12. Stop at the human-review gate unless explicit approval is recorded.
