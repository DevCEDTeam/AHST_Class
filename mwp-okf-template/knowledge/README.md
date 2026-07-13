# Repository-Level OKF Knowledge Bundle

This directory is an Open Knowledge Format (OKF) v0.1 knowledge bundle: a
directory of Markdown documents with YAML frontmatter.

Each document carries structured metadata (`type`, `title`, `description`,
`resource`, `tags`, `timestamp`) so that humans, tools and different AI
agents can locate, filter and interpret it. The exact schema follows the
applicable OKF version — do not invent mandatory fields or extensions and
attribute them to the published specification without verification.

An OKF bundle is human-readable, agent-readable, vendor-neutral,
versionable in Git, searchable, mountable on an ordinary filesystem, and
transferable without a proprietary runtime or mandatory SDK.

OKF packages knowledge. It does not orchestrate workflow stages, enforce
review gates, execute tools, schedule agents or control live processes —
that is the role of the numbered MWP stages in this repository.

## Contents

- `policies/sequential-workflow-boundary.md` — which activities the folder
  workflow governs, and which it never governs.
- `policies/human-review-gate.md` — what constitutes approval.
- `references/mwp-icm-thesis.md` — the scoped MWP / ICM claim and sources.
- `references/okf-format.md` — what OKF is and is not.
