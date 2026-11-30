# A3 CI device list configuration sync

The A3 device list for CI is maintained in **one place**: the repository
variable `A3_CI_DEVICE_LIST` of `tile-ai/tilelang-ascend` (GitHub web UI,
Settings -> Secrets and variables -> Actions -> Variables).

## How it works

1. **Edit** the variable in the web UI. Format: a comma-separated list of
   non-negative integers, e.g. `0,1,2,3`. Order is preserved; duplicates and
   non-numeric tokens are rejected; leading zeros are normalized (`00` == `0`).
2. **Run** the `Sync CI config` workflow manually (Actions -> Sync CI config ->
   Run workflow). It validates the value and publishes a snapshot to
   `a3-devices.json` on the `ci-config` branch. It only runs on the trusted
   default branch `ascendc_pto` of `tile-ai/tilelang-ascend`, on GitHub-hosted
   runners, and never executes PR code. No server login, no runner restart.
   The first reliably observed remote snapshot (SHA + config) is the baseline
   of the whole run: if another sync publishes concurrently, the run either
   reports a conflict (config value changed) or re-applies on top of
   unrelated-file-only changes — it never overwrites the other task's value.
   If that reliable initial snapshot cannot be established at all (e.g. the
   first fetch or init fails before the baseline exists), the sync stops with
   an error asking for a re-run instead of retrying onto a later head.
3. CI jobs (manual `workflow_dispatch`, scheduled, and fork PRs) all fetch the
   same snapshot: they resolve the `ci-config` branch head SHA once, read
   `a3-devices.json` at that SHA, and use that device list for the whole job.
   A config fetch failure fails the job **before** tests start; it never falls
   back to a local value or a single device. A2 and non-A3 jobs do not fetch
   the config at all.

## First-time deployment order

The change is split into two independently deployable commit groups so the
consumer is never switched on before a first valid snapshot exists. The
initial delivery (commits `e572e779`, `3cfa363c`, `462548b6`) must be merged
together with the follow-up hardening commits listed below — the earlier
sync-side commit alone is NOT safe to deploy on its own.

- Group 1 (sync side): initial commit `e572e779` **plus** the follow-up commit
  "[CI] Harden config sync publisher against concurrent branch loss"
  (`faabb20d`: first-guard version — NOT sufficient alone) **plus** the commit
  "[CI] Keep initial snapshot baseline across concurrent config updates"
  (first-observed-snapshot baseline and exit-code checking of git
  subcommands) **plus** the commit "[CI] Fail instead of rebasing when the
  initial snapshot is unreliable" (final sync-side fix: pre-baseline
  fetch/init failures fail with a re-run request instead of adopting a
  later-observed head). Files in this group:
  `.github/workflows/sync_ci_config.yml`, `.github/scripts/sync_ci_config.py`,
  `.github/scripts/ci_config_sync.py`. Nothing consumes the snapshot yet.
- Group 2 (consumer side): initial commit `3cfa363c` **plus** the follow-up
  commit "[CI] Pin config fetch source to the official ci-config snapshot"
  **plus** the commit "[CI] Enforce strict schema_version in the config
  validator" (consumers reject any schema_version other than the plain integer
  1). Files in this group: `.github/workflows/ci_cd.yml`,
  `.github/scripts/fetch_a3_devices.sh`, `.github/scripts/a3_config_fetch.sh`,
  `.github/scripts/validate_a3_devices.py`.

Deployment:

1. Merge group 1. Nothing consumes the snapshot yet.
2. Ensure the repository variable `A3_CI_DEVICE_LIST` is set, then run
   `Sync CI config` once on the default branch: this creates the `ci-config`
   branch and publishes the first `a3-devices.json`.
3. Verify the `ci-config` branch and `a3-devices.json` exist and are publicly
   readable.
4. Merge group 2 (the `ci_cd.yml` consumer change + fetch/validate scripts).
5. Run one manual CI job and one fork PR CI job; both must log the same
   config source, SHA and device list.

> The `Sync CI config` workflow is only discoverable (via Actions ->
> "Sync CI config" -> Run workflow) while the default branch is
> `ascendc_pto` — the branch the workflow is committed to and its
> production `if` guard references. If the default branch ever changes,
> both the workflow guard and its checkout `ref` must be updated together.

## Day-to-day operation

Edit the variable in the web UI, then click "Run workflow" on `Sync CI config`.
New jobs use the new snapshot; in-flight jobs keep the snapshot they fetched.

## Required settings

- The `Sync CI config` workflow needs `contents: write` (declared in the
  workflow file, scoped to the sync job only).
- Production sync runs only when `github.repository == tile-ai/tilelang-ascend`
  and the ref is `refs/heads/ascendc_pto`; keep that branch as the default
  branch (it currently is), or update both guards together if the default
  changes.
- Sync commits are authored by the fixed bot identity
  `tilelang-ci-config-sync[bot] <tilelang-ci-config-sync[bot]@users.noreply.github.com>`,
  set locally in the temporary repository by the script itself; no global git
  identity, PAT or ambient environment is required.
- Branch protection: this assumes the existing protection rules on
  `ci-config` allow the workflow token to push. If protection rejects the
  push, the sync fails loudly and leaves the previous snapshot intact — the
  tool never weakens or bypasses protection rules.
- The fetch consumer reads the fixed source `tile-ai/tilelang-ascend` ->
  `ci-config` -> `a3-devices.json` via the official GitHub endpoints only;
  no environment variable can redirect it.
- Published snapshots must carry `schema_version: 1` (plain JSON integer).
  Consumers reject missing, unknown, boolean, string or float versions before
  tests start; the sync publisher repairs/migrates non-conforming documents
  instead of treating them as current.
- No PAT, no server-side device list, no runner restart are required.

## Rollback

To revert the published device list, restore the previous value of
`A3_CI_DEVICE_LIST` in the web UI and run `Sync CI config` again. If the last
published file is broken (should not happen: a failed sync never overwrites
it), re-run the sync with a corrected variable; the previous snapshot on
`ci-config` remains intact until a successful publish. A same-value resync is
a no-op: it does not create a commit and keeps the previous `updated_at`.

To roll back the consumer change itself, revert group 2 (the `ci_cd.yml`
change + fetch/validate scripts) in a normal PR; the snapshot on `ci-config`
is unaffected. In an emergency, revert group 2 first — do not "disable" the
feature by setting an invalid device list, because a failed fetch fails every
A3 job before tests start.
