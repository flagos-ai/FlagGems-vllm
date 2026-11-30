"""CPU-only tests; run this file with unittest, without benchmark conftest."""

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HELPER = REPO / "benchmark" / "flashmla_glm_inputs.py"
spec = importlib.util.spec_from_file_location("flashmla_glm_inputs", HELPER)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class CasesTests(unittest.TestCase):
    def test_import_does_not_load_torch(self):
        code = (
            "import importlib.util,sys; "
            f"s=importlib.util.spec_from_file_location('helper',{str(HELPER)!r}); "
            "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "assert 'torch' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=10)

    def test_default_case_and_json(self):
        case = helper.load_cases(REPO / "benchmark/glm52_flashmla_cases.json")[0]
        self.assertEqual(
            (case["batch"], case["num_pages"], case["topk"]), (8, 3296, 2048)
        )
        self.assertEqual(case["softmax_scale"], 0.0625)
        self.assertEqual(case["data_source"], "synthetic")

    def test_invalid_cases(self):
        invalid = [
            {"batch": True},
            {"batch": 0},
            {"num_pages": 1},
            {"page_size": 3},
            {"topk": 65},
            {"heads": 128},
            {"softmax_scale": float("nan")},
            {"amplitude": -1},
            {"extra_kv": True},
            {"data_source": "production"},
            {"indices_policy": "request_pages"},
            {"holes": True},
            {"valid_counts": [1]},
            {"batch": 1, "valid_counts": [2049]},
            {"batch": 1, "valid_counts": [True]},
        ]
        for case in invalid:
            with self.subTest(case=case), self.assertRaises(ValueError):
                helper.validate_case(case)

    def test_duplicate_case_ids_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps([{}, {}]))
            with self.assertRaisesRegex(ValueError, "unique"):
                helper.load_cases(path)


class TensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        import torch

        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_pack_layout_scale_and_exact_values(self):
        source = torch.zeros((2, 576), dtype=torch.bfloat16)
        source[0, :128] = 448.0
        source[0, 128:256] = -224.0
        source[0, 256:384] = 1.0
        source[0, 384:512] = 0.0
        source[:, 512:] = torch.arange(64, dtype=torch.bfloat16)
        packed = helper.pack_fp8_po2(source, chunk_tokens=1)
        self.assertEqual(tuple(packed.shape), (2, 656))
        scales = packed[:, 512:528].contiguous().view(torch.float32)
        torch.testing.assert_close(
            scales[0], torch.tensor([1.0, 0.5, 2**-8, 1.0]), rtol=0, atol=0
        )
        torch.testing.assert_close(scales[1], torch.ones(4), rtol=0, atol=0)
        rope = packed[:, 528:].contiguous().view(torch.bfloat16)
        torch.testing.assert_close(rope, source[:, 512:], rtol=0, atol=0)
        torch.testing.assert_close(
            helper.unpack_fp8_po2(packed), source.float(), rtol=0, atol=0
        )

    def test_decoder_rejects_non_power_of_two_and_invalid_scales(self):
        packed = helper.pack_fp8_po2(torch.zeros((1, 576), dtype=torch.bfloat16))
        for bad in (1.5, 0.0, -1.0, float("inf"), float("nan"), 2**-120):
            altered = packed.clone()
            scales = torch.tensor([[bad, 1.0, 1.0, 1.0]], dtype=torch.float32)
            altered[:, 512:528] = scales.view(torch.uint8)
            with self.subTest(scale=bad), self.assertRaises(ValueError):
                helper.unpack_fp8_po2(altered)

    def test_zero_tiny_and_chunk_equivalence(self):
        source = torch.zeros((5, 576), dtype=torch.bfloat16)
        source[1:, :512] = 2**-125
        a = helper.pack_fp8_po2(source, chunk_tokens=2)
        b = helper.pack_fp8_po2(source, chunk_tokens=4096)
        self.assertTrue(torch.equal(a, b))
        scales = a[:, 512:528].contiguous().view(torch.float32)
        self.assertTrue(torch.equal(scales[0], torch.ones(4)))
        self.assertTrue(torch.equal(scales[1:], torch.full((4, 4), 2**-119)))
        self.assertTrue(bool(torch.isfinite(helper.unpack_fp8_po2(a)).all()))

    def test_seed_repeat_and_input_format_pair(self):
        case = {"batch": 2, "num_pages": 2, "topk": 64}
        a = helper.make_inputs(case, "bf16", seed=42)
        b = helper.make_inputs(case, "fp8", seed=42)
        c = helper.make_inputs(case, "fp8", seed=42)
        for key in ("q", "indices", "source_kv"):
            self.assertTrue(torch.equal(a[key], b[key]))
        for key in ("q", "kv", "indices", "source_kv"):
            self.assertTrue(torch.equal(b[key], c[key]))
            self.assertEqual(b["metadata"][key]["sha256"], c["metadata"][key]["sha256"])
        for row in a["indices"][:, 0]:
            self.assertEqual(row.unique().numel(), 64)
        self.assertEqual(b["source_kv"].device.type, "cpu")
        self.assertIn("Explicit", a["metadata"]["pool_provenance"])
        d = helper.make_inputs(case, "fp8", seed=43)
        self.assertNotEqual(b["metadata"]["q"]["sha256"], d["metadata"]["q"]["sha256"])
        self.assertFalse(torch.cuda.is_initialized())

    def test_valid_counts_and_empty_reference(self):
        inputs = helper.make_inputs(
            {"batch": 2, "num_pages": 1, "topk": 64, "valid_counts": [0, 1]},
            "bf16",
        )
        self.assertTrue(bool((inputs["indices"][0] == -1).all()))
        self.assertEqual(int((inputs["indices"][1] >= 0).sum()), 1)
        out, lse = helper.fp32_reference(inputs)
        self.assertEqual(tuple(out.shape), (2, 1, 64, 512))
        self.assertEqual(tuple(lse.shape), (2, 64, 1))
        self.assertTrue(bool((out[0] == 0).all()))
        self.assertTrue(bool(torch.isposinf(lse[0]).all()))
        index = int(inputs["indices"][1, 0, 0])
        expected = inputs["kv"].reshape(-1, 576)[index, :512].float()
        torch.testing.assert_close(out[1, 0], expected.expand(64, -1), rtol=0, atol=0)

    def test_reference_zero_query_uniform_and_actual_packed_cache(self):
        source = torch.zeros((1, 2, 1, 576), dtype=torch.bfloat16)
        source[0, 0, 0, :512] = 1.0
        source[0, 1, 0, :512] = 3.0
        q = torch.zeros((1, 1, 2, 576), dtype=torch.bfloat16)
        ids = torch.tensor([[[0, 1, -1, 100]]], dtype=torch.int32)
        for kv in (source, helper.pack_fp8_po2(source)):
            inputs = {"q": q, "kv": kv, "indices": ids, "source_kv": source * 999}
            out, lse = helper.fp32_reference(inputs)
            torch.testing.assert_close(
                out, torch.full((1, 1, 2, 512), 2.0), rtol=0, atol=0
            )
            torch.testing.assert_close(lse, torch.full((1, 2, 1), math.log(2)))
            self.assertEqual(out.dtype, torch.float32)

    def test_reference_nonuniform_scores_and_duplicate_indices(self):
        source = torch.zeros((1, 2, 1, 576), dtype=torch.bfloat16)
        source[0, 0, 0, 1:512] = 1.0
        source[0, 1, 0, 0] = 1.0
        source[0, 1, 0, 1:512] = 3.0
        q = torch.zeros((1, 1, 1, 576), dtype=torch.bfloat16)
        q[..., 0] = 1.0
        ids = torch.tensor([[[0, 1, 1]]], dtype=torch.int32)
        probability = 2 * math.e / (1 + 2 * math.e)
        expected = torch.full((1, 1, 1, 512), 1 + 2 * probability)
        expected[..., 0] = probability
        for kv in (source, helper.pack_fp8_po2(source)):
            out, lse = helper.fp32_reference(
                {"q": q, "kv": kv, "indices": ids}, scale=1.0
            )
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(
                lse, torch.full((1, 1, 1), math.log(1 + 2 * math.e))
            )

    def test_bad_packer_inputs_and_format(self):
        with self.assertRaises(ValueError):
            helper.pack_fp8_po2(torch.zeros((1, 576)))
        with self.assertRaises(ValueError):
            helper.pack_fp8_po2(
                torch.full((1, 576), float("nan"), dtype=torch.bfloat16)
            )
        with self.assertRaises(ValueError):
            helper.make_inputs({"num_pages": 1, "topk": 64}, "fp16")


if __name__ == "__main__":
    unittest.main()
