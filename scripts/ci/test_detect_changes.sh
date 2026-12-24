#!/usr/bin/env bash
# Exercise the workflow's routing step without fetching a branch or starting NPU jobs.
set -eo pipefail
if (( BASH_VERSINFO[0] < 4 )); then
    echo "The workflow requires Bash 4 or newer." >&2
    exit 1
fi
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Supply the file list normally produced by git diff.
sed -n '/^ *run_examples=false$/,/^ *echo "should_skip=/p' .github/workflows/ci_cd.yml > "$tmp/detect.sh"
check_route() {
    local examples=$1 pytest_only=$2 dirs=$3 experiment_dirs=$4 expected
    shift 4
    changed_files="$*" GITHUB_OUTPUT="$tmp/output" "$BASH" -e "$tmp/detect.sh" > /dev/null
    for expected in "run_examples=$examples" "run_pytest_only=$pytest_only" \
                    "test_dirs=$dirs" "experiment_dirs=$experiment_dirs" "should_skip=false"; do
        if ! grep -Fxq "$expected" "$tmp/output"; then
            echo "Expected $expected for $*" >&2
            cat "$tmp/output" >&2
            return 1
        fi
    done
    rm "$tmp/output"
}

example=examples/sample/op.py
experiment=examples_experiment/trial/op.py
test_file=testing/python/language/test_sample.py
check_route false true "" "" "$test_file"
check_route true false sample "" "$example" "$test_file"
check_route true false sample "" "$test_file" "$example"
check_route true false "" trial "$experiment" "$test_file"
check_route true false sample trial "$example" "$experiment" "$test_file"
