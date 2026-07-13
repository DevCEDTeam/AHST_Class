---
type: reference
title: Open Knowledge Format (OKF) v0.1
description: What OKF is, what it packages, and what it does not do.
resource: https://cloud.google.com/blog/products/data-analytics/how-the-open-knowledge-format-can-improve-data-sharing
tags:
  - okf
  - knowledge
  - metadata
  - portability
timestamp: 2026-07-13T00:00:00Z
---

# Open Knowledge Format (OKF) v0.1

OKF v0.1 represents a knowledge bundle as a directory of Markdown documents
with YAML frontmatter. Structured metadata may include fields such as
`type`, `title`, `description`, `resource`, `tags` and `timestamp`.

An OKF bundle is intended to be human-readable, agent-readable,
vendor-neutral, versionable in Git, searchable and indexable, mountable on
an ordinary filesystem, and transferable without a proprietary runtime or
mandatory SDK.

OKF formalizes a knowledge-packaging convention. It does not independently
orchestrate workflow stages, enforce review gates, execute tools, schedule
agents or control live processes.

Follow the applicable OKF version exactly. Do not invent mandatory fields
or extensions and attribute them to the published specification without
verification.
