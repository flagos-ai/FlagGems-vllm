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

import unittest
from pathlib import Path

from check_operator_paths import declared_functions, valid_operator_path


class OperatorPathsTest(unittest.TestCase):
    def test_accepts_generic_operator_package(self):
        self.assertTrue(
            valid_operator_path(Path("src/flaggems_vllm/ops/FLA/chunk_kda.py"))
        )

    def test_accepts_backend_ops_package(self):
        self.assertTrue(
            valid_operator_path(
                Path("src/flaggems_vllm/runtime/backend/_metax/ops/fused_moe.py")
            )
        )

    def test_accepts_backend_fla_under_ops(self):
        self.assertTrue(
            valid_operator_path(
                Path("src/flaggems_vllm/runtime/backend/_metax/ops/FLA/chunk_kda.py")
            )
        )

    def test_rejects_backend_fla_outside_ops(self):
        self.assertFalse(
            valid_operator_path(
                Path("src/flaggems_vllm/runtime/backend/_metax/FLA/chunk_kda.py")
            )
        )

    def test_rejects_backend_root_operator(self):
        self.assertFalse(
            valid_operator_path(
                Path("src/flaggems_vllm/runtime/backend/_metax/chunk_kda.py")
            )
        )

    def test_only_registered_top_level_functions_are_operator_entries(self):
        source = "def chunk_kda():\n    pass\n\ndef helper():\n    pass\n"
        self.assertEqual(declared_functions(source, {"chunk_kda"}), {"chunk_kda"})


if __name__ == "__main__":
    unittest.main()
