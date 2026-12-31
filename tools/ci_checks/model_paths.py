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

"""Model operator paths shared by the rule checks. Never import device code."""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path

if __package__:
    from .check_init_exports import extract_all_list
else:
    from check_init_exports import extract_all_list

MODELS_ROOT = Path("src/flaggems_vllm/models")


def model_backend(path: Path) -> str | None:
    """Return 'common' for defaults, the vendor for overrides, or None."""
    if MODELS_ROOT not in path.parents:
        return None
    parts = path.relative_to(MODELS_ROOT).parts
    if len(parts) >= 3 and parts[:2] == ("common", "ops"):
        return "common"
    if len(parts) >= 4 and parts[2] == "ops":
        model, backend = parts[:2]
        if model == backend == "common" or backend.startswith("_"):
            return None
        return backend
    return None


@lru_cache(maxsize=1)
def _model_exports(root: Path) -> dict[tuple[str, str], set[str]]:
    """Map (model, implementation filename stem) to its public operator IDs."""
    exports = {}
    for init in sorted(root.glob("**/ops/__init__.py")):
        model = init.relative_to(root).parts[0]
        try:
            tree = ast.parse(init.read_text(encoding="utf-8"), filename=str(init))
        except SyntaxError:
            # check_init_exports reports malformed files.
            continue
        public = set(extract_all_list(tree) or [])
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                stem = node.module.split(".")[-1]
                for alias in node.names:
                    name = alias.asname or alias.name
                    if name in public:
                        exports.setdefault((model, stem), set()).add(name)
    return exports


def model_operator_ids(path: Path) -> set[str]:
    """Resolve an implementation or its matching accuracy/benchmark filename."""
    if path.suffix != ".py" or path.name == "__init__.py":
        return set()
    if model_backend(path):
        model = path.relative_to(MODELS_ROOT).parts[0]
        stem = path.stem
    elif (
        len(path.parts) == 4
        and path.parts[0] in ("tests", "benchmark")
        and path.parts[1] == "test_models"
        and path.stem.startswith("test_")
    ):
        model = path.parts[2]
        stem = path.stem.removeprefix("test_")
    else:
        return set()
    return _model_exports(MODELS_ROOT.resolve()).get((model, stem), {stem})


def model_test_path(root: Path, op_id: str) -> Path | None:
    """Model tests and benchmarks use the implementation stem, not always the ID."""
    for (model, stem), names in _model_exports(MODELS_ROOT.resolve()).items():
        if op_id in names:
            return root / "test_models" / model / f"test_{stem}.py"
    return None
