#!/usr/bin/env python3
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
"""Assert that each vendor really dispatches to its own operator module.

After the runtime split, the four fused ops keep a portable implementation in
``flaggems_vllm/ops/<op>.py`` and vendor-specific ones under
``runtime/backend/_<vendor>/ops/<op>.py``.  ``SpecOpRegistrar`` rebinds
``flaggems_vllm.<op>`` to the vendor function, so the only way to know the
split actually took effect is to look at ``__module__`` at runtime.

Usage::

    python3 tools/check_vendor_dispatch.py            # check this machine
    python3 tools/check_vendor_dispatch.py --json     # machine readable
"""

from __future__ import annotations

import argparse
import json
import sys

import flaggems_vllm

# op -> (vendor that must own it, expected module suffix)
_DISPATCH = {
    "fused_qk_rmsnorm_rope_gate": {
        "ascend": "_ascend.ops.fused_qk_rmsnorm_rope_gate",
        "hygon": "_hygon.ops.fused_qk_rmsnorm_rope_gate",
        "metax": "_metax.ops.fused_qk_rmsnorm_rope_gate",
        "mthreads": "_mthreads.ops.fused_qk_rmsnorm_rope_gate",
        "thead": "_thead.ops.fused_qk_rmsnorm_rope_gate",
    },
    "fused_qk_norm_rope": {
        "ascend": "_ascend.ops.fused_qk_norm_rope",
        "hygon": "_hygon.ops.fused_qk_norm_rope",
        "metax": "_metax.ops.fused_qk_norm_rope",
        "mthreads": "_mthreads.ops.fused_qk_norm_rope",
        "thead": "_thead.ops.fused_qk_norm_rope",
    },
    "fused_mla_kv_concat": {
        "ascend": "_ascend.ops.fused_mla_kv_concat",
        "hygon": "_hygon.ops.fused_mla_kv_concat",
        "metax": "_metax.ops.fused_mla_kv_concat",
        "mthreads": "_mthreads.ops.fused_mla_kv_concat",
        "thead": "_thead.ops.fused_mla_kv_concat",
    },
}


def _vendor() -> str:
    try:
        return str(flaggems_vllm.vendor_name)
    except Exception:
        return str(getattr(flaggems_vllm, "vendor_name", "") or "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="emit JSON only")
    args = ap.parse_args()

    vendor = _vendor()
    rows = []
    rc = 0
    for op, table in _DISPATCH.items():
        fn = getattr(flaggems_vllm, op, None)
        if fn is None:
            rows.append(
                {"op": op, "module": None, "expected": table.get(vendor), "ok": False}
            )
            rc = 1
            continue
        module = getattr(fn, "__module__", "")
        expected = table.get(vendor)
        if expected is None:
            # this vendor has no specialised copy: it must run the portable one
            ok = module.endswith(f"ops.{op}")
            expected = f"ops.{op} (portable)"
        else:
            ok = module.endswith(expected)
        rows.append({"op": op, "module": module, "expected": expected, "ok": bool(ok)})
        if not ok:
            rc = 1

    if args.json:
        print(json.dumps({"vendor": vendor, "rows": rows}, indent=2))
    else:
        print(f"[dispatch] vendor={vendor}")
        for r in rows:
            mark = "OK  " if r["ok"] else "FAIL"
            print(f"  {mark} {r['op']:<28} module={r['module']}")
            if not r["ok"]:
                print(f"       expected {r['expected']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
