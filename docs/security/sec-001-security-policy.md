# Security policy and threat model

> **Document control:** SEC-001 · Active reference · Custodian: Repository maintainer

## Purpose and scope

This document sets repository-level security practices for source code,
configuration, CI, deployment support, and research artifacts. It is a
practical policy for this research repository, not a security certification or
a claim of compliance with an agency standard.

## Assets and boundaries

Assets include source and workflow integrity; GitHub and host credentials;
self-hosted runner configuration; training-host access; checkpoints, replay
data, and logs; the external game server; dependency and ROM provenance; and
captured frames or other data that may reveal private information.

The [CI operations guide](../operations/ops-001-ci-setup.md) describes the
current hosted and self-hosted runner arrangement. Pull request code executes
on a GitHub-hosted runner in the documented workflow. The self-hosted runner
has access to more valuable host resources and is restricted to the private
repository by current operating practice. The game server may be reached over
the local network or tailnet as described in
[OPS-002](../operations/ops-002-game-server.md). These boundaries are
operational assumptions and must be rechecked when workflows or deployments
change.

*Correction, 2026-12-24.* The repository has been public since 2026-12-03, so
"restricted to the private repository" above and "do not attach a self-hosted
runner to a public repository" below no longer describe what is done. The
runner still serves this repository. What protects it: pull request code runs
on GitHub-hosted runners, workflows from forks need the owner's approval, and
jobs on the runner start by a manual dispatch, which needs write access, or, for
`campaign-driver.yml` only, after a successful CI run whose code comes from this repository, not a
fork. Whether that is enough beside a permanent brain is decided in the
security review of [GOV-040](../governance/gov-040-ready-for-birth-plan.md).

*Update, 2026-12-28.* The repository is private again (owner), so the runner no
longer serves a public one. GitHub's branch rules and secret scanning are off
with it ([OPS-001](../operations/ops-001-ci-setup.md), note of that day).

*Update, later on 2026-12-28.* The repository is public again (owner), so the
runner serves a public one once more. Branch rules, secret scanning, push
protection and the owner's approval of fork workflows are all on.

**The permanent brain and its diary** will be the asset to protect most: they
cannot be made again ([ADR-018](../decisions/adr-018-care-of-the-permanent-brain.md)).
Neither exists yet. GOV-040 B5 lists what must be in place first: an account of
its own, no network, no path from any workflow or test job, add-only backups,
and an independent review.

## Required handling

- Never commit passwords, tokens, private keys, tailnet credentials, RCON
  credentials, or other secrets. Keep runner environment files outside the
  repository with access limited to the service account; rotate credentials
  promptly if exposure is suspected.
- Keep untrusted pull request code on hosted runners. Do not attach a
  self-hosted runner to a public repository or run unreviewed code on a host
  holding deployment credentials or unique research state.
- Give workflows only the permissions they need. Review triggers, checkout
  behavior, third-party actions, and dependency changes before expanding
  access.
- Obtain dependencies and game assets from documented sources, preserve
  checksums where available, and review applicable licenses before
  redistribution.
- Review logs, frames, captures, and experiment artifacts for credentials or
  private data before sharing them outside the repository.
- Follow the recovery and backup practices in
  [OPS-005](../operations/ops-005-operations.md); a backup is not verified
  until restoration has been checked.

## Reporting a vulnerability

Do not publish exploit details or credentials in a public issue. Use GitHub's
private vulnerability reporting feature if it is enabled for this repository.
Otherwise, contact the repository maintainer privately through an established
repository-owner channel. Do not include live secrets in the initial report.

The maintainer should acknowledge and triage the report, identify affected
code and deployments, contain exposure (including credential rotation where
appropriate), prepare and verify a correction, and coordinate disclosure with
the reporter. No response-time guarantee is currently established.

## Incident response and review

For suspected exposure, revoke or rotate affected credentials first, then
identify affected commits, workflow runs, hosts, and artifacts. Preserve
relevant logs where safe, remove exposed copies where possible, and record the
incident and corrective action in the repository's operational records.
History rewriting does not replace credential rotation.

Review this policy after a security incident, a material workflow or host
change, or a change to secret handling. The current CI limitations and manual
operating steps are recorded in [OPS-001](../operations/ops-001-ci-setup.md);
in particular, manual dispatch and deployment workflows require deliberate
operator review. This policy does not assert that every deployment is hardened
or that the repository meets NIST or other compliance requirements.

**Review, 2026-12-03 (a material change: the repository is public again, as
`RyanMoore-phys/SkyBot`, with the self-hosted runner kept).** The "private
repository" boundary in *Assets and boundaries* no longer holds. It is replaced by:
- dispatch-only or same-repository guards on every self-hosted job;
- approval of fork pull-request workflows for all outside contributors;
- GitHub-owned actions only.

Before publication:
- history was rewritten to remove a personal email address, LAN and tailnet
  addresses and home-folder paths;
- 174 Actions runs whose logs printed host values were deleted;
- no credential was ever found in history or logs, so none needed rotation.

The record, the checks and the one open item (GitHub's garbage collection of
the pre-rewrite commits) are in [OPS-001](../operations/ops-001-ci-setup.md)'s
dated note of the same day.

## Dependency alerts: review of 2026-12-07

**Owner (verbatim):** "review the dependabot alerts meanwhile, seems there is alot of vulnerabilities, please look into these."

**What they were.** All 60 open alerts (5 critical, 36 high, 19 medium) name ONE package, Pillow, in ONE
manifest, `docker/trainer/requirements.txt` (`Pillow==11.3.0`, the Kubernetes trainer image of OPS-009). Every advisory is
fixed in Pillow 13.0.0.

**Real exposure: low.** Almost every advisory needs Pillow to OPEN or SAVE a crafted file (TIFF, PDF, GIF, PSD, fonts,
EPS through Ghostscript and so on). SkyBot's code only calls `Image.fromarray(frame).resize(...)` on frames that the
simulators already produced as arrays (`vizdoom_env.py`, `wrappers.py`, the player adapter) and draws on its own
viewer images; it never opens an image file from outside. Versions in use: `main`'s `venv_mc` 12.3.0, the Mac venv
12.3.0, the shared cluster venv 13.0.0, CI 12.3.0. The trainer image is not used by any current run.

**Upgrade check (before any change).** A fixed set of 21 frames (20 random, 1 gradient; 240 x 320 RGB) resized to
32/56/64/84/96 px with BOX, BILINEAR, NEAREST, BICUBIC and LANCZOS, plus grayscale BILINEAR, hashes to the same value
(`dd37061f28302aa0`) under Pillow 12.3.0 on `main`, 12.3.0 on the Mac and 13.0.0 in the shared venv. The upgrade does
not change what SkyBot sees.

**Done:** `docker/trainer/requirements.txt` pins `Pillow==13.0.0`, `requirements.txt` requires `>=13.0.0`, and CI installs
13.0.0. The alerts close when these reach the default branch (the `Adjustments` pull request).

**Not done, the owner's call:** upgrading `main`'s `venv_mc` and the Mac venv (a download from PyPI). It is held while
reference-test waves run on `venv_mc` (jobs 578-594): replacing a package under running jobs is avoided even when outputs
match.

**Correction, the same day (CI run on `6ed5879` failed).** Pillow 13.0.0 requires Python 3.11 or newer. CI mirrors
`main`'s `venv_mc`, which is Python 3.10.22 (as are the Mac venv and the trainer image's host-compatible base), so pip
found no 13.0.0 for it and the smoke job failed at install. The shared cluster venv that passed the hash check above is
Python 3.14. My error: I checked that the outputs matched, but not whether the package installs on the hosts' Python.
Fixed in the next commit:
- both requirement files pin by Python version: 12.3.0 below 3.11 (the newest release for 3.10), 13.0.0 from 3.11;
- CI is back on 12.3.0, matching `venv_mc`.

**What this leaves open.** On Python 3.10 Pillow stops at 12.3.0, which fixes the 18 alerts patched in 12.1.1-12.3.0.
The 42 fixed only in 13.0.0 remain until the hosts move to Python 3.11 or newer. That move takes torch, ViZDoom and the
rest of `venv_mc` with it, so it is a separate, owner-decided change with its own regression check. The exposure stays
as assessed above: SkyBot never opens an outside image file with Pillow.

**2026-12-10: moved to Python 3.15** (owner: "I want you to pin skybot and the lab to 3.15 python"; OPS-012 section 12,
after the matched learning check passed). `requirements.txt`, `docker/trainer/requirements.txt` and CI now require
Pillow 13.0.0 with no Python 3.10 line, so the 42 remaining alerts can close. `venv_mc` (Python 3.10, Pillow 12.3.0)
stays on `main` for MineRL only, which is not used by any current wave.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [GOV-007](../governance/gov-007-contributor-and-change-guide.md): Contributor and change guide
- [OPS-008](../operations/ops-008-host-access.md): Host access: how to reach `main`, and what is never in this repository
- [SEC-002](sec-002-cluster-and-aiops-threat-model.md): Cluster and AIOps threat model
<!-- backlinks:end -->
