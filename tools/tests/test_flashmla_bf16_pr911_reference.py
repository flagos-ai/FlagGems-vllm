# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only PR911 reference tests, independent of production and conftest.

Run with ``python -m unittest tools.tests.test_flashmla_bf16_pr911_reference``.
Set FLASHMLA_PR911_REFERENCE_ROOT to a checkout/source snapshot containing
tests/ref.py and tests/kernelkit/compare.py to also verify exact upstream parity.
Those optional tests hash-check the source before loading only its reference
and comparator functions through AST, without importing upstream GPU code.
"""

import ast
import hashlib
import math
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

import torch

from tests.flashmla_bf16_pr911_utils import (
    REFERENCE_PROVENANCE,
    compare_pr911_pair,
    pr911_reference,
)
from tests.flashmla_bf16_test_utils import CRITERIA, make_cpu_inputs

PINNED_COMMIT = "395cb3afbb331fef7b1b21e9340861b9436b42d8"
PINNED_SOURCES = {
    "tests/ref.py": "696b87713465a958ec9540903e8a4876106f28638467468fa0070c96182de4f6",
    "tests/kernelkit/compare.py": "208a51ced47aea5389cc7db6eb26d473c22c4d68a739ab180633448390a4de74",
}


def _inputs(batch=1):
    return {
        "q": torch.zeros((batch, 1, 64, 576), dtype=torch.bfloat16),
        "kv": torch.zeros((1, 64, 1, 576), dtype=torch.bfloat16),
        "indices": torch.full((batch, 1, 2048), -1, dtype=torch.int32),
        "sink": None,
    }


def _answer_pair():
    return (
        torch.ones((1, 1, 64, 512), dtype=torch.bfloat16),
        torch.ones((1, 64, 1), dtype=torch.float32),
    )


def _comparison_cases():
    # Unchanged elements supply enough energy that single-element cases test
    # the elementwise OR rule independently of the energy-cosine requirement.
    just_below_abs = torch.tensor(0.001, dtype=torch.bfloat16)
    just_above_abs = torch.nextafter(
        just_below_abs, torch.tensor(math.inf, dtype=torch.bfloat16)
    )
    cases = (
        ("out_abs_below", 0, 0.0, float(just_below_abs), True),
        ("out_abs_above", 0, 0.0, float(just_above_abs), False),
        ("out_relative_below", 0, 1.0, 1.0 + 2 / 128, True),
        ("out_relative_above", 0, 1.0, 1.0 + 3 / 128, False),
        ("lse_abs_below", 1, 0.0, 0.999e-6, True),
        ("lse_abs_above", 1, 0.0, 1.001e-6, False),
        ("lse_relative_below", 1, 1.0, 1.0 + 0.000122, True),
        ("lse_relative_above", 1, 1.0, 1.0 + 0.000123, False),
    )
    for name, component, ref_value, actual_value, passed in cases:
        reference = _answer_pair()
        actual = tuple(t.clone() for t in reference)
        reference[component].flatten()[0] = ref_value
        actual[component].flatten()[0] = actual_value
        yield name, actual, reference, passed
    for name, component, ref_value, actual_value in (
        ("out_energy_only", 0, 1.0, 1.0 + 1 / 128),
        ("lse_energy_only", 1, 1e-5, 1.05e-5),
    ):
        reference = _answer_pair()
        actual = tuple(t.clone() for t in reference)
        reference[component].fill_(ref_value)
        actual[component].fill_(actual_value)
        yield name, actual, reference, False
    for component in (0, 1):
        reference = _answer_pair()
        reference[component].flatten()[:3] = torch.tensor(
            [math.nan, math.inf, -math.inf], dtype=reference[component].dtype
        )
        actual = tuple(t.clone() for t in reference)
        yield f"nonfinite_{component}_match", actual, reference, True
        for index, replacement in ((0, 0.0), (1, -math.inf), (2, math.inf)):
            changed = tuple(t.clone() for t in actual)
            changed[component].flatten()[index] = replacement
            yield f"nonfinite_{component}_{index}_mismatch", changed, reference, False


class CPUCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, old_threads)

    def setUp(self):
        self.cuda_initialized = torch.cuda.is_initialized()

    def tearDown(self):
        self.assertEqual(torch.cuda.is_initialized(), self.cuda_initialized)


class ReferenceTests(CPUCase):
    def test_pinned_provenance(self):
        self.assertEqual(REFERENCE_PROVENANCE["upstream_commit"], PINNED_COMMIT)
        for name in ("reference", "comparator"):
            record = REFERENCE_PROVENANCE[name]
            self.assertEqual(record["sha256"], PINNED_SOURCES[record["path"]])

    def test_empty_rows_have_zero_bf16_output_and_positive_infinite_lse(self):
        out, lse = pr911_reference(_inputs(2))
        self.assertEqual(out.shape, (2, 1, 64, 512))
        self.assertEqual(lse.shape, (2, 64, 1))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(lse.dtype, torch.float32)
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(lse.device.type, "cpu")
        self.assertTrue(bool((out == 0).all()))
        self.assertTrue(bool(torch.isposinf(lse).all()))

    def test_single_key_returns_selected_bf16_value_and_scaled_score(self):
        inputs = _inputs()
        inputs["indices"][0, 0, 0] = 7
        inputs["q"][..., 0] = 2.0
        value = (torch.arange(576) % 7).to(torch.bfloat16) / 8
        value[0] = 3.0
        inputs["kv"][0, 7, 0] = value
        out, lse = pr911_reference(inputs)
        torch.testing.assert_close(
            out[0, 0], value[:512].expand(64, -1), rtol=0, atol=0
        )
        torch.testing.assert_close(lse, torch.full_like(lse, 0.375), rtol=0, atol=0)

    def test_duplicate_indices_retain_multiplicity(self):
        inputs = _inputs()
        inputs["indices"][0, 0, :3] = torch.tensor([1, 1, 2])
        inputs["kv"][0, 1, 0] = 1.0
        inputs["kv"][0, 2, 0] = 4.0
        out, lse = pr911_reference(inputs)
        torch.testing.assert_close(out, torch.full_like(out, 2.0), rtol=0, atol=0)
        torch.testing.assert_close(
            lse, torch.full_like(lse, math.log(3)), rtol=0, atol=0
        )

    def test_sink_scales_output_without_changing_lse_or_empty_rows(self):
        for sink, expected in ((0.0, 8 / 3), (math.inf, 0.0), (-math.inf, 4.0)):
            with self.subTest(sink=sink):
                inputs = _inputs(2)
                inputs["indices"][0, 0, :2] = torch.tensor([1, 2])
                inputs["kv"][0, 1, 0] = 2.0
                inputs["kv"][0, 2, 0] = 6.0
                inputs["sink"] = torch.full((64,), sink, dtype=torch.float32)
                out, lse = pr911_reference(inputs)
                torch.testing.assert_close(
                    out[0], torch.full_like(out[0], expected), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    lse[0], torch.full_like(lse[0], math.log(2)), rtol=0, atol=0
                )
                self.assertTrue(bool((out[1] == 0).all()))
                self.assertTrue(bool(torch.isposinf(lse[1]).all()))

    def test_positive_zero_and_negative_finite_scales(self):
        inputs = _inputs()
        inputs["indices"][0, 0, :2] = torch.tensor([1, 2])
        inputs["q"][..., 0] = 1.0
        inputs["kv"][0, 1, 0] = 1.0
        inputs["kv"][0, 2, 0] = 3.0
        for scale in (0.0625, 0.0, -0.0625):
            with self.subTest(scale=scale):
                out, lse = pr911_reference(inputs, scale=scale)
                scores = torch.tensor([1.0, 3.0]) * scale
                expected_lse = scores.logsumexp(0)
                expected_out = (
                    (torch.exp(scores - expected_lse) * torch.tensor([1.0, 3.0]))
                    .sum()
                    .to(torch.bfloat16)
                )
                torch.testing.assert_close(
                    out, torch.full_like(out, expected_out), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    lse, torch.full_like(lse, expected_lse), rtol=0, atol=0
                )

    def test_cache_nans_are_zeroed_before_qk_and_pv_without_mutating_input(self):
        inputs = _inputs()
        inputs["indices"][0, 0, 0] = 7
        inputs["kv"][0, 7, 0] = 2.0
        inputs["kv"][0, 7, 0, 3] = math.nan
        snapshots = {
            name: value.clone() for name, value in inputs.items() if value is not None
        }
        out, lse = pr911_reference(inputs)
        expected = torch.full_like(out, 2.0)
        expected[..., 3] = 0.0
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(lse, torch.zeros_like(lse), rtol=0, atol=0)
        self.assertTrue(bool(torch.isnan(inputs["kv"][0, 7, 0, 3])))
        for name, original in snapshots.items():
            torch.testing.assert_close(
                inputs[name], original, rtol=0, atol=0, equal_nan=True
            )

    def test_page_padding_is_excluded_from_logical_cache(self):
        inputs = make_cpu_inputs(2, pages=32, seed=91, amplitude=0.1)
        expected = pr911_reference(inputs)
        storage = torch.full((32, 65, 1, 576), math.nan, dtype=torch.bfloat16)
        storage[:, :64].copy_(inputs["kv"])
        inputs["kv"] = storage[:, :64]
        self.assertFalse(inputs["kv"].is_contiguous())
        for actual, reference in zip(pr911_reference(inputs), expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertTrue(bool(torch.isnan(storage[:, 64]).all()))

    def test_rejects_invalid_input_dtype_shape_indices_and_scale(self):
        invalid = (
            ("q", torch.zeros((1, 1, 64, 576), dtype=torch.float32)),
            ("kv", torch.zeros((1, 64, 1, 576), dtype=torch.float32)),
            ("indices", torch.zeros((1, 1, 2048), dtype=torch.int64)),
            ("q", torch.zeros((1, 1, 4, 576), dtype=torch.bfloat16)),
            ("kv", torch.zeros((1, 65, 1, 576), dtype=torch.bfloat16)),
            ("indices", torch.zeros((1, 1, 2047), dtype=torch.int32)),
            ("sink", torch.zeros(64, dtype=torch.bfloat16)),
            ("sink", torch.zeros(63, dtype=torch.float32)),
        )
        for key, value in invalid:
            with self.subTest(key=key, shape=value.shape, dtype=value.dtype):
                inputs = _inputs()
                inputs[key] = value
                with self.assertRaises((TypeError, ValueError)):
                    pr911_reference(inputs)
        for index in (-2, 64):
            with self.subTest(index=index):
                inputs = _inputs()
                inputs["indices"][0, 0, 0] = index
                with self.assertRaises((TypeError, ValueError)):
                    pr911_reference(inputs)
        for scale in (math.nan, math.inf, -math.inf, True, torch.tensor(0.0625)):
            with self.subTest(scale=scale), self.assertRaises((TypeError, ValueError)):
                pr911_reference(_inputs(), scale=scale)


class ComparatorTests(CPUCase):
    def test_threshold_or_rule_energy_and_nonfinite_masks(self):
        for name, actual, reference, passed in _comparison_cases():
            with self.subTest(name=name):
                result = compare_pr911_pair(actual, reference)
                self.assertEqual(result["passed"], passed)
                if "energy_only" in name:
                    component = "out" if name.startswith("out") else "lse"
                    self.assertEqual(result[component]["bad_finite_elements"], 0)
                    self.assertGreater(
                        abs(result[component]["energy_cosine_difference"]),
                        CRITERIA[component]["cos_diff_tol"],
                    )

    def test_rejects_dtype_mismatch_even_when_values_are_identical(self):
        reference = _answer_pair()
        for component, wrong_dtype in ((0, torch.float32), (1, torch.bfloat16)):
            wrong = list(reference)
            wrong[component] = wrong[component].to(wrong_dtype)
            for actual, expected in (
                (wrong, reference),
                (reference, wrong),
                (wrong, wrong),
            ):
                with self.subTest(component=component), self.assertRaises(
                    (TypeError, ValueError)
                ):
                    compare_pr911_pair(actual, expected)

    def test_rejects_shape_mismatch(self):
        reference = _answer_pair()
        wrong = (reference[0][:, :, :4], reference[1])
        with self.assertRaises((TypeError, ValueError)):
            compare_pr911_pair(wrong, reference)


def _load_pinned_functions(root, relative, names, namespace):
    path = root / relative
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != PINNED_SOURCES[relative]:
        raise ValueError(f"Pinned upstream source hash mismatch: {relative}")
    tree = ast.parse(source, filename=str(path))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in functions} != set(names):
        raise ValueError(f"Missing pinned functions in {relative}")
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return {name: namespace[name] for name in names}


@unittest.skipUnless(
    os.environ.get("FLASHMLA_PR911_REFERENCE_ROOT"),
    "Set FLASHMLA_PR911_REFERENCE_ROOT for pinned upstream parity",
)
class PinnedUpstreamParityTests(CPUCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        root = Path(os.environ["FLASHMLA_PR911_REFERENCE_ROOT"])
        namespace = {
            "torch": torch,
            "Optional": Optional,
            "Tuple": Tuple,
            "List": List,
            "TestParam": SimpleNamespace,
            "TestcaseForDecode": SimpleNamespace,
            "KVScope": SimpleNamespace,
            "is_on_ascend_platform": lambda: False,
        }
        cls.upstream_reference = staticmethod(
            _load_pinned_functions(
                root, "tests/ref.py", ("ref_sparse_attn_decode",), namespace
            )["ref_sparse_attn_decode"]
        )
        functions = _load_pinned_functions(
            root,
            "tests/kernelkit/compare.py",
            ("get_cos_diff", "check_is_allclose"),
            namespace,
        )
        cls.upstream_compare = staticmethod(functions["check_is_allclose"])

    def test_reference_matches_pinned_operation_order_bitwise(self):
        cases = (
            ("short", "none", 0.0625, False),
            ("short", "finite", 0.0625, False),
            ("short", "positive_inf", 0.0625, False),
            ("short", "negative_inf", 0.0625, False),
            ("duplicates", "none", 0.0, False),
            ("holes", "none", -0.0625, False),
            ("short", "finite", 0.0625, True),
        )
        for number, (mode, sink, scale, padded) in enumerate(cases):
            with self.subTest(mode=mode, sink=sink, scale=scale, padded=padded):
                inputs = make_cpu_inputs(
                    8,
                    pages=32,
                    mode=mode,
                    sink=sink,
                    seed=911 + number,
                    padded_pages=padded,
                )
                # Include cache NaNs; upstream explicitly zeroes these before QK.
                inputs["kv"][0, 0, 0, 3] = math.nan
                p = SimpleNamespace(
                    h_kv=1,
                    decode=SimpleNamespace(b=8),
                    s_q=1,
                    h_q=64,
                    d_qk=576,
                    d_v=512,
                )
                t = SimpleNamespace(
                    q=inputs["q"],
                    sm_scale=scale,
                    attn_sink=inputs["sink"],
                    extra_kv_scope=None,
                    kv_scope=SimpleNamespace(
                        blocked_k=inputs["kv"].contiguous(),
                        indices_in_kvcache=inputs["indices"],
                        topk_length=None,
                    ),
                )
                # Upstream requires contiguous pages. Removing page padding
                # preserves logical BF16 values for the helper's layout adapter.
                expected = self.upstream_reference(p, t)
                actual = pr911_reference(inputs, scale=scale)
                for got, want in zip(actual, expected):
                    self.assertEqual(got.dtype, want.dtype)
                    self.assertTrue(torch.equal(got, want))

    def test_comparator_matches_pinned_threshold_and_anomaly_semantics(self):
        for case, actual, reference, passed in _comparison_cases():
            with self.subTest(case=case):
                result = compare_pr911_pair(actual, reference)
                upstream = {
                    name: self.upstream_compare(
                        name, got, want, quiet=True, **CRITERIA[name]
                    )
                    for name, got, want in zip(("out", "lse"), actual, reference)
                }
                self.assertEqual(all(upstream.values()), passed)
                self.assertEqual(result["passed"], passed)
                for name in ("out", "lse"):
                    self.assertEqual(result[name]["passed"], upstream[name])


if __name__ == "__main__":
    unittest.main()
