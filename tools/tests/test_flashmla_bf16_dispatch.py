# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the real T-Head public registration and BF16 rejection path.

Run with the T-Head Python stack, without making any GPU visible::

    GEMS_VENDOR=thead CUDA_VISIBLE_DEVICES= PYTHONPATH=src \
        python -m unittest tools.tests.test_flashmla_bf16_dispatch -v

These tests do not patch dispatch, backend availability, or kernel functions.
GPU semantic tests cover the supported path and individual device-side layouts.
"""

import importlib
import unittest

import torch


class PublicBF16DispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import flaggems_vllm

        if flaggems_vllm.vendor_name != "thead":
            raise unittest.SkipTest("Requires the T-Head backend registration")
        cls.public = flaggems_vllm
        cls.generic = importlib.import_module(
            "flaggems_vllm.ops.flash_mla_with_kvcache"
        )
        cls.backend = importlib.import_module(
            "flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache"
        )
        cls.bf16 = importlib.import_module(
            "flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_v32_bf16"
        )

    def test_registered_entry_and_generic_metadata_identity(self):
        self.assertIs(
            self.public.flash_mla_with_kvcache, self.backend.flash_mla_with_kvcache
        )
        self.assertIsNot(
            self.public.flash_mla_with_kvcache, self.generic.flash_mla_with_kvcache
        )
        self.assertIs(
            self.backend.flash_mla_with_kvcache_generic,
            self.generic.flash_mla_with_kvcache,
        )
        self.assertIs(self.backend.FlashMLASchedMeta, self.generic.FlashMLASchedMeta)

    def test_generic_factory_returns_fresh_uninitialized_metadata(self):
        first, first_splits = self.generic.get_mla_metadata()
        second, second_splits = self.generic.get_mla_metadata()
        self.assertIsInstance(first, self.generic.FlashMLASchedMeta)
        self.assertIsNot(first, second)
        self.assertIsNone(first_splits)
        self.assertIsNone(second_splits)
        self.assertEqual(
            vars(first),
            {
                "have_initialized": False,
                "config": None,
                "tile_scheduler_metadata": None,
                "num_splits": None,
            },
        )

    def test_cpu_calls_reject_before_mutating_metadata_or_output(self):
        """A BF16 call must never reach the generic FP8 validator or allocate CUDA."""
        q = torch.empty((1, 1, 64, 576), dtype=torch.bfloat16, device="cpu")
        kv = torch.empty((64, 64, 1, 576), dtype=torch.bfloat16, device="cpu")
        indices = torch.zeros((1, 1, 2048), dtype=torch.int32, device="cpu")
        out = torch.full((1, 1, 64, 512), -97.0, dtype=torch.bfloat16, device="cpu")
        unchanged_out = out.clone()
        unchanged_cuda_state = torch.cuda.is_initialized()
        extra = torch.empty((1,), dtype=torch.int32, device="cpu")
        cases = (
            {},
            {"is_fp8_kvcache": True},
            {"causal": True},
            {"head_dim_v": 576},
            {"num_splits": extra},
            {"topk_length": extra},
            {"extra_k_cache": kv},
            {"extra_indices_in_kvcache": indices},
            {"extra_topk_length": extra},
            {"softmax_scale": float("nan")},
            {"tile_scheduler_metadata": object()},
        )
        for override in cases:
            with self.subTest(override=tuple(override)):
                metadata = self.generic.get_mla_metadata()[0]
                initial_metadata = vars(metadata).copy()
                arguments = dict(
                    q=q,
                    k_cache=kv,
                    block_table=None,
                    cache_seqlens=None,
                    head_dim_v=512,
                    tile_scheduler_metadata=metadata,
                    softmax_scale=0.0625,
                    is_fp8_kvcache=False,
                    indices=indices,
                    out=out,
                )
                arguments.update(override)
                with self.assertRaisesRegex(NotImplementedError, "BF16"):
                    self.public.flash_mla_with_kvcache(**arguments)
                self.assertEqual(vars(metadata), initial_metadata)
                self.assertTrue(torch.equal(out, unchanged_out))
                self.assertEqual(torch.cuda.is_initialized(), unchanged_cuda_state)

    def test_static_b8_metadata_survives_pipeline_transition(self):
        """The B8 legacy schedule owns a key without allocating device buffers."""
        q = torch.empty((8, 1, 64, 576), dtype=torch.bfloat16, device="cpu")
        metadata = self.generic.get_mla_metadata()[0]
        storage = self.bf16._schedule_storage(q, 8, 2048, metadata)
        self.assertEqual(storage, (None, None))
        key = metadata._thead_v32_bf16_schedule_key
        owner = self.bf16._validate_pr1049_metadata(q, 8, 2048, metadata)
        metadata._pr1049_bf16_decode_owner = owner
        self.assertEqual(self.bf16._schedule_storage(q, 8, 2048, metadata), storage)
        self.assertEqual(
            self.bf16._validate_pr1049_metadata(q, 8, 2048, metadata), owner
        )
        self.assertEqual(metadata._thead_v32_bf16_schedule_key, key)
        self.assertIsNone(metadata.tile_scheduler_metadata)
        self.assertIsNone(metadata.num_splits)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.bf16._validate_pr1049_metadata(q, 4, 2048, metadata)

    def test_static_b8_pipeline_rejects_foreign_key_and_storage(self):
        q = torch.empty((8, 1, 64, 576), dtype=torch.bfloat16, device="cpu")
        for field, shape in (
            ("tile_scheduler_metadata", (20, 8)),
            ("num_splits", (9,)),
        ):
            with self.subTest(field=field):
                metadata = self.generic.get_mla_metadata()[0]
                self.bf16._schedule_storage(q, 8, 2048, metadata)
                setattr(metadata, field, torch.empty(shape, dtype=torch.int32))
                with self.assertRaisesRegex(
                    ValueError, "must not carry device buffers"
                ):
                    self.bf16._validate_pr1049_metadata(q, 8, 2048, metadata)
        metadata = self.generic.get_mla_metadata()[0]
        self.bf16._schedule_storage(q, 8, 2048, metadata)
        key = metadata._thead_v32_bf16_schedule_key
        metadata._thead_v32_bf16_schedule_key = ("foreign-static-b8",) + key[1:]
        with self.assertRaisesRegex(ValueError, "unowned|changed"):
            self.bf16._validate_pr1049_metadata(q, 8, 2048, metadata)


if __name__ == "__main__":
    unittest.main()
