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
"""Print which implementation the public KDA entries resolve to.

Run this on a benchmark host *before* collecting any timing row: the number is
only meaningful when the entry resolves into this repository's source tree
(either the portable module or the vendor overlay), not into some other
installed copy of ``flaggems_vllm``.

    python tools/kda_provenance.py [--json]

Exits non-zero when an entry resolves outside ``<repo>/src/flaggems_vllm``.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys

ENTRIES = (
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_with_fused_gate",
    "chunk_kda_with_fused_gate_fwd",
    "fused_kda_gate",
    "fused_kda_gate_beta",
)


def _dig(obj):
    """Unwrap decorators such as libtuner/libtentry wrappers."""
    seen = set()
    while hasattr(obj, "fn") and id(obj) not in seen:
        seen.add(id(obj))
        obj = obj.fn
    return obj


def collect():
    from flaggems_vllm.ops import FLA

    rows = []
    for name in ENTRIES:
        entry = getattr(FLA, name, None)
        if entry is None:
            rows.append({"entry": name, "state": "MISSING"})
            continue
        fn = _dig(entry)
        path = inspect.getsourcefile(fn) or "?"
        md5 = "?"
        try:
            with open(path, "rb") as handle:
                md5 = hashlib.md5(handle.read()).hexdigest()
        except OSError:
            pass
        rows.append(
            {
                "entry": name,
                "state": "ok",
                "module": getattr(fn, "__module__", "?"),
                "file": path,
                "md5": md5,
            }
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    rows = collect()
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"{'entry':<34}{'module':<52}{'md5'}")
        for row in rows:
            if row["state"] != "ok":
                print(f"{row['entry']:<34}{'<MISSING>':<52}-")
                continue
            print(f"{row['entry']:<34}{row['module']:<52}{row['md5']}")
            print(f"{'':<34}{row['file']}")

    outside = [
        row
        for row in rows
        if row["state"] == "ok"
        and "/flaggems_vllm/" not in row["file"].replace("\\", "/")
    ]
    if outside:
        print(
            "\nERROR: these entries resolve outside the flaggems_vllm source "
            "tree: " + ", ".join(row["entry"] for row in outside),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
