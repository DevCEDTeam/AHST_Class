# CLAUDE.md — AHST_Class

Memory file for Claude sessions working in this repository and its sibling
projects. Rebuilt 2026-07-17 from the logseq-notes session history.

## What this repo is

Course materials for the AHST trading class: analysis notebooks
(`market_breadth_engine_4.ipynb`, `CRS_Discretionary_Screen_2.ipynb`,
`GLDM_Delta_Rollover_TLT_Hedge_Live.ipynb`), Python analyses
(`8C_GapFade_Analysis.py`, `alpha_vantage_live.py`), and reference documents
(momentum procedures, stationarity, trade rationalization). Files are large;
read selectively, never wholesale.

## Related repositories (same owner, DevCEDTeam)

- **logseq-notes** — standalone MWP/ICM + OKF workspace (nine numbered
  stages `00_intake/`…`90_archive/`, OKF knowledge bundle, structure
  validator). Split out of this repo via `git subtree split`; do not
  re-add the folder here.
- **Logseq** — fork of the Logseq app plus GCP deploy tooling under
  `deploy/gcp/` (see runbook below).

## Git workflow rules

- Develop on the session's designated `claude/...` branch; never push to a
  different branch without explicit permission.
- After a PR from the designated branch merges, restart the branch from
  `origin/main` (`git checkout -B <branch> origin/<default>`); never stack
  new commits on merged history. Force-with-lease push is fine when the
  branch holds only already-merged history.
- Open PRs only when asked. The user often says "merge it" — merge via the
  GitHub MCP tools, then clean up (unsubscribe watchers, delete stale
  scheduled check-ins).
- Do not put model identifiers in commits, PRs, or pushed artifacts.

## MWP / ICM + OKF language rules (applies to logseq-notes content)

- MWP/ICM = workflow orchestration layer; OKF = portable knowledge
  representation layer. Never describe them as the same standard, as
  proving each other, or as mutually required.
- The agent remains; folders displace only some framework-level
  coordination. Never claim "folders eliminate agents", "MWP proves this
  mathematically", or that a validator pass equals human release approval.
- Folder workflows govern only sequential, reviewable, file-centered work.
  They never govern live trading or any real-time execution lane
  (including the 07:00–08:25 PDT window under ScriptBoundaryGuard).

## Logseq GCP deploy runbook (repo: DevCEDTeam/Logseq)

- Deploy from **Cloud Shell** (or any gcloud-authenticated machine), never
  from inside the target VM. Claude Code cloud sessions cannot run gcloud.
- Command: `cd ~/Logseq && git pull` then
  ` DRIVE_PASS='<same password every time>' ./deploy/gcp/deploy_vm.sh`
  (leading space keeps the password out of shell history).
- Project `dashboard-vm-260502-1551`, zone `us-central1-a`, VM `logseq-vm`,
  static IP `logseq-ip` (34.63.67.210), data disk `logseq-drive` (20 GB,
  auto-delete off — survives VM recreation).
- The firewall (`allow-logseq-http`) is locked to Cloudflare edge IPs by
  `cloudflare_firewall.sh`. Direct hits on the static IP time out BY
  DESIGN; access goes through the Cloudflare-proxied hostname
  (`logseq.<domain>`), where TLS terminates. Re-run the firewall script
  occasionally to refresh ranges.
- WebDAV drive at `/drive/`, user `logseq`, password = `DRIVE_PASS`.
- Known gotcha (fixed in `deploy_vm.sh`, keep in mind for similar scripts):
  `gcloud compute instances update-container` validates mounts against the
  VM's stored konlet `gce-container-declaration` metadata, not the live
  disk attachment. A stale declaration wedges updates with "cannot be [rw]
  if the disk is attached in [ro] mode" even when the disk is READ_WRITE.
  Remedy: delete the VM with `--keep-disks=data` and recreate (the script
  now self-heals this).
- `gcloud` in Cloud Shell prints repeated "Regional Access Boundary …
  Gaia id not found" lines for this account — harmless noise, ignore.

## AMP Futures margin checks

- Policy (standing notice, not a daily bulletin): US equity-index margins
  are set to 25% during the US overnight session (from 5:00 PM CT) until
  shortly after CPI, PPI, Nonfarm Payrolls (7:30 AM CT) and FOMC
  (1:00 PM CT) releases; then normal day-trade margins resume. Day-trade
  margins double above $100k account balance; not available in the last
  15 minutes of a session.
- Release dates come from the BLS schedules and the Fed FOMC calendar —
  the AMP news page links out rather than listing dates.
- The full current margin table is embedded as static HTML in
  `ampfutures.com/trading-info/margins` inside the HubSpot widget
  `hs_cos_wrapper_widget_1625159333258` — no JS rendering needed; curl with
  a browser user-agent and parse.

## Environment facts (Claude Code cloud sessions)

- Network egress is a per-environment allowlist. `ampfutures.com` is
  allowed; BLS, the Fed, archive.org, and raw IPs are not (add domains in
  claude.ai/code → environment settings; changes may need a new session).
- No gcloud, no ssh client, no GitHub CLI — use GitHub MCP tools; repos
  outside session scope need `add_repo`. New GitHub repos cannot be
  created from a session (integration 403) — ask the user to create empty
  repos, then push.
- Headless Chromium at `/opt/pw-browsers/chromium` needs the proxy passed
  explicitly and may still fail TLS (no certutil for the NSS store);
  prefer plain curl + HTML parsing when the data is server-rendered.
