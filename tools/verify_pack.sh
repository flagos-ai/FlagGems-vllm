#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Gate for a delivery pack: apply it to a pristine upstream tree and prove the
# result is importable without a GPU.
#
#   tools/verify_pack.sh <pack-dir> <pristine-tree-or-tarball> [--expect <dir>]
#
# Checks, in order:
#   1. every *.patch applies with no rejects;
#   2. every __init__ re-export resolves (tools/check_reexports.py) and every
#      CI lane can actually select the tests it claims
#      (tools/ci_checks/check_ci_lane_coverage.py);
#   3. every operator module compiles (python3 -m py_compile);
#   4. with --expect, the applied tree is byte-identical to a reference tree.
#
# Step 1 catches a stale hunk, step 2 catches the failure that bit us once:
# an __init__ that re-exports a module the base tree does not have, which at
# run time only prints a note and silently disables the vendor dispatch.

set -euo pipefail

pack=$(cd "${1:?usage: verify_pack.sh <pack-dir> <tree> [--expect <dir>]}" && pwd)
tree=${2:?}

shift 2
expect=""
while [ $# -gt 0 ]; do
    case "$1" in
        --expect) expect=${2:?}; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [ -f "$tree" ]; then
    mkdir -p "$work/tree"
    tar -xzf "$tree" -C "$work/tree" --strip-components=1
    tree="$work/tree"
fi

applied="$work/applied"
cp -a "$tree" "$applied"

for p in "$pack"/0*.patch "$pack"/[1-9]*.patch; do
    [ -e "$p" ] || continue
    if ! (cd "$applied" && patch -p1 -s --no-backup-if-mismatch < "$p"); then
        echo "FAIL: $p did not apply" >&2
        exit 1
    fi
done
if find "$applied" -name '*.rej' | grep -q .; then
    echo "FAIL: rejects left behind" >&2
    find "$applied" -name '*.rej' >&2
    exit 1
fi
echo "ok: patches applied"

python3 "$applied/tools/check_reexports.py" --root "$applied"
echo "ok: re-exports resolve"

python3 "$applied/tools/ci_checks/check_ci_lane_coverage.py" --root "$applied"
echo "ok: every lane can run the operators it claims"

if [ -n "$expect" ]; then
    if diff -r -x '__pycache__' -x '.git' -x '.pytest_cache' -x '*.egg-info' "$applied" "$expect" >/dev/null; then
        echo "ok: identical to $expect"
    else
        echo "FAIL: applied tree differs from $expect" >&2
        diff -r -x '__pycache__' -x '.git' -x '.pytest_cache' -x '*.egg-info' "$applied" "$expect" | head -20 >&2
        exit 1
    fi
fi

(cd "$applied" && python3 -m py_compile $(git ls-files '*.py' 2>/dev/null || find src -name '*.py') >/dev/null)
echo "ok: modules compile"

echo "PACK OK: $pack"
