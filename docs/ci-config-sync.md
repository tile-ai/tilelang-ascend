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
3. CI jobs (manual `workflow_dispatch`, scheduled, and fork PRs) all fetch the
   same snapshot: they resolve the `ci-config` branch head SHA once, read
   `a3-devices.json` at that SHA, and use that device list for the whole job.
   A config fetch failure fails the job **before** tests start; it never falls
   back to a local value or a single device. A2 and non-A3 jobs do not fetch
   the config at all.

## First-time deployment order

The change is split into two independently deployable commits so the consumer
is never switched on before a first valid snapshot exists:

1. Merge commit 1 (`Sync CI config` workflow + `sync_ci_config.py` scripts).
   Nothing consumes the snapshot yet.
2. Ensure the repository variable `A3_CI_DEVICE_LIST` is set, then run
   `Sync CI config` once on the default branch: this creates the `ci-config`
   branch and publishes the first `a3-devices.json`.
3. Verify the `ci-config` branch and `a3-devices.json` exist and are publicly
   readable.
4. Merge commit 2 (the `ci_cd.yml` consumer change + fetch/validate scripts).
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
  workflow file, scoped to that workflow only).
- Production sync runs only when `github.repository == tile-ai/tilelang-ascend`
  and the ref is `refs/heads/ascendc_pto`; keep that branch as the default
  branch (it currently is), or update both guards together if the default
  changes.
- No PAT, no server-side device list, no runner restart, no branch protection
  changes are required.

## Rollback

To revert the published device list, restore the previous value of
`A3_CI_DEVICE_LIST` in the web UI and run `Sync CI config` again. If the last
published file is broken (should not happen: a failed sync never overwrites
it), re-run the sync with a corrected variable; the previous snapshot on
`ci-config` remains intact until a successful publish.

To roll back the consumer change itself, revert commit 2 (the `ci_cd.yml`
change + fetch/validate scripts) in a normal PR; the snapshot on `ci-config`
is unaffected. In an emergency, revert commit 2 first — do not "disable" the
feature by setting an invalid device list, because a failed fetch fails every
A3 job before tests start.
