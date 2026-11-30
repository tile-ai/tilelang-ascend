#!/usr/bin/env python3
"""Production entry point: validate vars.A3_CI_DEVICE_LIST and publish it to
the ci-config branch of tile-ai/tilelang-ascend.

The publish target (repository, branch, file, upstream URL) is fixed here;
no environment variable can redirect it. Only GITHUB_TOKEN (auth) and
A3_CI_DEVICE_LIST (the variable being published) are read from the
environment. See docs/ci-config-sync.md.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ci_config_sync  # noqa: E402

REPO = "tile-ai/tilelang-ascend"
BRANCH = "ci-config"
FILE = "a3-devices.json"


def main():
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        print("::error::GITHUB_TOKEN is not set")
        return 1
    raw = os.environ.get("A3_CI_DEVICE_LIST", "")
    return ci_config_sync.sync_publish(
        raw,
        token=token,
        remote_url="https://github.com/%s.git" % REPO,
        branch=BRANCH,
        file=FILE,
    )


if __name__ == "__main__":
    sys.exit(main())