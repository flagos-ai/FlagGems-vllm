# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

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
OP_NAME = "fused_minimax_m3_qknorm_rope_kv_insert"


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

    def test_enflame_exports_the_normal_operator_name(self):
        tree = ast.parse(ENFLAME_OP.read_text(encoding="utf-8"))
        self.assertIn(
            OP_NAME,
            {node.name for node in tree.body if isinstance(node, ast.FunctionDef)},
        )
        exports = ENFLAME_OPS.read_text(encoding="utf-8")
        self.assertIn(f'"{OP_NAME}"', exports)
        self.assertNotIn(f"_launch_{OP_NAME}", exports)


class WrapperDispatchTest(unittest.TestCase):
    def setUp(self):
        # Load the real backend without running device detection or importing
        # operator packages. Only the parent package initializers are bypassed.
        package_root = REPO_ROOT / "src/flaggems_vllm"
        prefix = "_flaggems_dispatch_test"
        parents = {}
        for name, path in (
            (prefix, package_root),
            (f"{prefix}.runtime", package_root / "runtime"),
        ):
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            parents[name] = module
        modules = patch.dict(sys.modules, parents)
        modules.start()
        self.addCleanup(modules.stop)
        self.backend = importlib.import_module(f"{prefix}.runtime.backend")
        self.boundaries = []

        def default_impl(buffer, delta=1):
            buffer.append(("generic", delta))

        def wrapper(buffer, delta=1):
            self.boundaries.append("custom_op")
            self.slot.implementation(buffer, delta=delta)

        self.wrapper = wrapper
        self.default_impl = default_impl
        self.slot = self.backend.register_op_wrapper(wrapper, default_impl)
        self.registry = {"my_op": wrapper}

    def apply(self, *events):
        vendor, arch, compiler = events or (self.event(), self.event(), self.event())
        with (
            patch.object(self.backend, "_state", vendor),
            patch.object(self.backend, "BackendArchEvent", return_value=arch),
            patch.object(self.backend, "TritonVersionEvent", return_value=compiler),
        ):
            self.backend.SpecOpRegistrar(self.registry, vendor="test_vendor").apply()

    @staticmethod
    def event(implementation=None, available=True, name="my_op"):
        return Mock(
            is_available=Mock(return_value=available),
            get_ops=Mock(
                return_value=[] if implementation is None else [(name, implementation)]
            ),
        )

    def test_no_override_uses_generic_implementation(self):
        self.apply()
        buffer = []
        self.registry["my_op"](buffer, delta=3)
        self.assertEqual(buffer, [("generic", 3)])
        self.assertEqual(self.boundaries, ["custom_op"])

    def test_vendor_override_preserves_wrapper_and_other_exports(self):
        other_exports = {"my_op": self.wrapper}

        def vendor_impl(buffer, delta=1):
            buffer.append(("vendor", delta))

        self.apply(self.event(vendor_impl), self.event(), self.event())
        self.assertIs(self.registry["my_op"], self.wrapper)
        buffer = []
        other_exports["my_op"](buffer, delta=7)
        self.assertEqual(buffer, [("vendor", 7)])
        self.assertEqual(self.boundaries, ["custom_op"])

    def test_vendor_arch_and_compiler_precedence(self):
        implementations = [Mock(), Mock(), Mock()]
        events = [self.event(implementation) for implementation in implementations]
        self.apply(*events)
        self.assertIs(self.slot.implementation, implementations[-1])
        for event in events:
            event.get_ops.assert_called_once_with("test_vendor")
        # Reapplying the registrar is safe and retains the public wrapper.
        self.apply(*events)
        self.assertIs(self.registry["my_op"], self.wrapper)
        self.assertIs(self.slot.implementation, implementations[-1])

    def test_unavailable_event_does_not_override(self):
        vendor, arch, compiler = Mock(), Mock(), Mock()
        inactive = self.event(compiler, available=False)
        self.apply(self.event(vendor), self.event(arch), inactive)
        self.assertIs(self.slot.implementation, arch)
        inactive.get_ops.assert_not_called()

    def test_wrapper_reexport_cannot_become_its_own_implementation(self):
        self.apply(self.event(self.wrapper), self.event(), self.event())
        buffer = []
        self.registry["my_op"](buffer)
        self.assertEqual(buffer, [("generic", 1)])
        self.assertEqual(self.boundaries, ["custom_op"])

    def test_normal_ops_are_replaced_and_new_exports_are_added(self):
        original, replacement, new_op = Mock(), Mock(), Mock()
        self.registry["normal_op"] = original
        self.apply(
            self.event(replacement, name="normal_op"),
            self.event(new_op, name="new_op"),
            self.event(),
        )
        self.assertIs(self.registry["normal_op"], replacement)
        self.assertIs(self.registry["new_op"], new_op)
        self.assertIs(self.slot.implementation, self.default_impl)

    def test_backend_exception_propagates_without_generic_fallback(self):
        unsupported = Mock(side_effect=NotImplementedError("unsupported layout"))
        self.apply(self.event(unsupported), self.event(), self.event())
        buffer = []
        with self.assertRaisesRegex(NotImplementedError, "unsupported layout"):
            self.registry["my_op"](buffer)
        self.assertEqual(buffer, [])

    def test_wrapper_cannot_be_registered_twice(self):
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.backend.register_op_wrapper(self.wrapper, Mock())


if __name__ == "__main__":
    unittest.main()
