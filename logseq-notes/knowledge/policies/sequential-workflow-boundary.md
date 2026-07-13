---
type: policy
title: Sequential Workflow Boundary
description: Defines the activities governed by the MWP folder workflow.
resource: internal://governance/sequential-workflow-boundary
tags:
  - mwp
  - icm
  - workflow
  - human-review
timestamp: 2026-07-13T00:00:00Z
---

# Sequential Workflow Boundary

This policy applies only to staged, non-real-time work that permits human
review before progression to the next stage.

## Governed

Workflows that are substantially sequential, file-centered, stage-based,
auditable, interruptible and suitable for explicit human review between
steps: document-production pipelines, audit staging, evidence organization,
regulatory filing preparation, legal-document drafting, research synthesis,
technical-documentation preparation, publication review and release-packet
assembly.

## Never governed

Concurrent or latency-sensitive execution lanes: real-time market-data
processing, order-routing logic, position monitoring, live risk controls,
concurrent event consumers, low-latency alerts, emergency shutdown logic,
time-critical API supervision, and the 07:00–08:25 PDT live-trading window
governed by ScriptBoundaryGuard. These remain controlled by executable
framework code, runtime services, schedulers, state machines, queues,
locks, monitoring systems and safety guards.

A folder may contain documentation and evidence concerning a real-time
system, but the folder structure must not be represented as the runtime
control plane for that system.
