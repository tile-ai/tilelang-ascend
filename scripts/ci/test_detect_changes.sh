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
# The later skip check makes an independent decision. Every case below
# includes a framework test, so neither step should skip it.
sed -n '/^ *skip_pytest=true$/,/^ *echo "skip_pytest=/p' .github/workflows/ci_cd.yml > "$tmp/skip.sh"
check_route() {
    local examples=$1 pytest_only=$2 dirs=$3 experiment_dirs=$4 pytest_files=$5 expected
    shift 5
    changed_files="$*" GITHUB_OUTPUT="$tmp/output" "$BASH" -e "$tmp/detect.sh" > /dev/null
    changed_files="$*" GITHUB_OUTPUT="$tmp/output" "$BASH" -e "$tmp/skip.sh" > /dev/null
    for expected in "run_examples=$examples" "run_pytest_only=$pytest_only" \
                    "test_dirs=$dirs" "experiment_dirs=$experiment_dirs" \
                    "pytest_files=$pytest_files" "should_skip=false" "skip_pytest=false"; do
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
test_dir=testing/python/language/
check_route false true "" "" "$test_dir" "$test_file"
check_route true false sample "" "$test_dir" "$example" "$test_file"
check_route true false sample "" "$test_dir" "$test_file" "$example"
check_route true false "" trial "$test_dir" "$experiment" "$test_file"
check_route true false sample trial "$test_dir" "$example" "$experiment" "$test_file"
check_route false true "" "" "$test_file testing/python/other/test_b.py" \
    "$test_file" testing/python/other/test_b.py
check_route false true "" "" "$test_file testing/python/other/test_b.py testing/python/other/test_c.py" \
    "$test_file" testing/python/other/test_{b,c}.py
check_route false true "" "" "$test_dir" "$test_file" "${test_dir}"test_{b,c,d}.py
check_route false true "" "" "" "$test_file" testing/python/other/test_{b,c,d}.py
migrated_dir_file=examples/xllm_kernels/utils.py
framework_file=testing/python/language/test_ascend_compile_flags.py
check_route true false xllm_kernels "" "$test_dir" "$migrated_dir_file" "$framework_file"
check_route true false xllm_kernels "" "$test_dir" "$framework_file" "$migrated_dir_file"

# An example directory can have no legacy scripts after migration. Exercise
# the real runner without invoking any operators or requiring an NPU.
mkdir -p "$tmp/examples/empty" "$tmp/testing/python" "$tmp/bin"
sed '1s|^#!/bin/bash$|#!/usr/bin/env bash|' examples/bench_test.sh > "$tmp/examples/bench_test.sh"
# Extract the container test command without the surrounding bash -c quotes.
sed -n '/^              cd examples$/,/^            "$/p' .github/workflows/ci_cd.yml |
    sed '$d; s/^          //; s/\\\(["$]\)/\1/g' > "$tmp/run.sh"
awk '/^        id: check_results$/ { step=1 }
     step && /^        run: [|]$/ { body=1; next }
     body && /[^[:space:]]/ && !/^          / { exit }
     body { sub(/^          /, ""); print }' .github/workflows/ci_cd.yml > "$tmp/summary.sh"
cat > "$tmp/bin/pytest" <<'PYTEST'
#!/usr/bin/env bash
printf '%s\n' pytest "$@" >> "$CALLS"
if [[ "$2" == ../examples/* ]]; then RESULT=$OPERATOR_RESULT; fi
if [[ "$RESULT" == 0 ]]; then echo "1 passed"; else echo "1 failed"; fi
exit "$RESULT"
PYTEST
chmod +x "$tmp/bin/pytest"
export GITHUB_OUTPUT="$tmp/output" CALLS="$tmp/calls" PATH="$tmp/bin:$PATH"
cd "$tmp/examples"
check_framework() {
    local result=$1 status=0
    shift
    RESULT=$result "$BASH" bench_test.sh --dirs empty "$@" > "$tmp/bench.log" 2>&1 || status=$?
    if [[ $status != "$result" || ! -s "$CALLS" ]] || ! grep -Fxq "$(cd .. && pwd)/testing/python/" "$CALLS"; then
        cat "$tmp/bench.log" >&2
        exit 1
    fi
    rm "$CALLS"
}
check_framework 0
check_framework 7
check_framework 7 --coverage
RESULT=7 "$BASH" bench_test.sh --skip-pytest --dirs empty > "$tmp/bench.log" 2>&1
test ! -f "$CALLS"

# The resolver can fail after printing part of a list. Never run that subset
# or report a successful job from the framework tests alone.
cd "$tmp"
cat > bin/python <<'RESOLVER'
#!/usr/bin/env bash
[[ $2 == list-tests ]] || exit 1
if [[ $PARTIAL == yes ]]; then echo examples/empty/test_partial.py; fi
exit "$RESOLVER_RC"
RESOLVER
chmod +x bin/python
export RUN_EXAMPLES=true SKIP_PYTEST=false TEST_DIRS_ARG="--dirs empty"
export RUN_PYTEST_ONLY=false A3_MULTICARD=0 EXPERIMENT_DIRS_ARG="" PYTEST_MARKERS=""
export RESULT=0 OPERATOR_RESULT=0
check_resolver() {
    local status=0
    : > "$GITHUB_OUTPUT"
    PARTIAL=$1 RESOLVER_RC=$2 "$BASH" -e run.sh > run.log 2>&1 || status=$?
    if [[ $status != "$3" ]] || ! grep -Fxq "test_exit_code=$3" "$GITHUB_OUTPUT" ||
        ! grep -Fq 'testing/python/' "$CALLS"; then
        cat run.log >&2
        exit 1
    fi
    if [[ "$1" == yes && "$2" == 0 ]]; then
        test "$(grep -cFx pytest "$CALLS")" -eq 2
        grep -Fxq "../examples/empty/test_partial.py" "$CALLS"
        if [[ "$3" == 0 ]]; then
            grep -Fq "operator files: 1" "$GITHUB_OUTPUT"
        fi
    elif [[ $(grep -cFx pytest "$CALLS") != 1 ]]; then
        echo "Unexpected operator test invocation" >&2
        exit 1
    fi
    if [[ "$1" == no && "$2" == 0 ]]; then
        grep -Fxq "pytest_scope=framework skipped: false, operator files: 0" "$GITHUB_OUTPUT"
    fi
    rm "$CALLS"
}
check_resolver yes 0 0
check_resolver no 0 0
check_resolver no 23 1
check_resolver yes 23 1
# The workflow must propagate a failure of either suite independently.
RESULT=1 check_resolver yes 0 1
OPERATOR_RESULT=1 check_resolver yes 0 1

# With no legacy scripts, A3 shards do not print a bench pass rate.
# A successful command needs actual targets, even if the log mentions pytest.
echo "pytest" > examples/test_output.log
check_summary() {
    local status=0
    : > "$GITHUB_OUTPUT"
    NO_LEGACY_SCRIPTS=true PYTEST_SCOPE="$1" TEST_EXIT_CODE="$2" \
        "$BASH" -e summary.sh > summary.log 2>&1 || status=$?
    test "$status" -eq "$3"
    grep -Fxq "test_status=$4" "$GITHUB_OUTPUT"
}
scope="A3 framework files: 2, operator files: 3"
check_summary "$scope" 0 0 passed
check_summary "$scope" 1 1 error
check_summary "" 0 1 error

# A successful runner exit alone does not prove framework Pytest ran.
# Simulate the historical early return in the temporary copy.
printf '#!/usr/bin/env bash\nexit 0\n' > examples/bench_test.sh
for has_operator in no yes; do
    # A stale step output must not stand in for this runner invocation.
    echo 'framework_pytest_exit_code=0' > "$GITHUB_OUTPUT"
    if PARTIAL=$has_operator RESOLVER_RC=0 "$BASH" -e run.sh > run.log 2>&1; then
        echo "An early exit skipped the requested framework tests" >&2
        exit 1
    fi
    grep -Fq "Missing framework pytest result" run.log
    grep -Fxq "test_exit_code=1" "$GITHUB_OUTPUT"
    if [[ $has_operator == yes ]]; then
        grep -Fxq "../examples/empty/test_partial.py" "$CALLS"
    else
        test ! -f "$CALLS"
    fi
done
