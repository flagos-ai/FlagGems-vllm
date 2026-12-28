# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHARED_OP = (
    REPO_ROOT / "src/flaggems_vllm/ops/fused_minimax_m3_qknorm_rope_kv_insert.py"
)
ENFLAME_OP = (
    REPO_ROOT / "src/flaggems_vllm/runtime/backend/_enflame/ops/"
    "fused_minimax_m3_qknorm_rope_kv_insert.py"
)
ENFLAME_OPS = REPO_ROOT / "src/flaggems_vllm/runtime/backend/_enflame/ops/__init__.py"
CUSTOM_OP_NAME = "flaggems_vllm::fused_minimax_m3_qknorm_rope_kv_insert"
LAUNCHER_NAME = "_launch_fused_minimax_m3_qknorm_rope_kv_insert"


def custom_op_names(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if not (
            isinstance(function, ast.Attribute)
            and function.attr == "custom_op"
            and isinstance(function.value, ast.Attribute)
            and function.value.attr == "library"
            and isinstance(function.value.value, ast.Name)
            and function.value.value.id == "torch"
        ):
            continue
        if node.args and isinstance(node.args[0], ast.Constant):
            names.append(node.args[0].value)
    return names


class MinimaxCustomOpRegistrationTest(unittest.TestCase):
    def test_custom_op_has_one_process_global_registration(self):
        registrations = custom_op_names(SHARED_OP) + custom_op_names(ENFLAME_OP)
        self.assertEqual(registrations.count(CUSTOM_OP_NAME), 1)

    def test_enflame_exports_a_launcher_for_the_shared_registrar(self):
        tree = ast.parse(ENFLAME_OP.read_text(encoding="utf-8"))
        self.assertIn(
            LAUNCHER_NAME,
            {node.name for node in tree.body if isinstance(node, ast.FunctionDef)},
        )
        exports = ENFLAME_OPS.read_text(encoding="utf-8")
        self.assertIn(LAUNCHER_NAME, exports)
        self.assertNotIn('"fused_minimax_m3_qknorm_rope_kv_insert"', exports)


if __name__ == "__main__":
    unittest.main()
