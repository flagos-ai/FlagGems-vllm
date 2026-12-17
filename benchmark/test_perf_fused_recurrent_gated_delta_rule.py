# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Flat-path alias for the recurrent gated-delta-rule (GDN) benchmark.

QA/CDash harnesses address perf targets by the flat convention
``benchmark/test_perf_<op>.py`` and drive them with the benchmark-suite
options (``--level core``, ``--record=json``, ``--mode kernel``, ...).
Run from outside the ``benchmark/`` package, a detached copy of the
benchmark has no ``conftest.py`` in its rootdir chain, so pytest rejects
``--level core`` with "unrecognized arguments".

The canonical benchmark for this operator lives in
``benchmark/test_FLA/test_fused_recurrent_gated_delta_rule.py``.  This
module re-exports its test function under the flat file name so both
paths collect the exact same cases, oracle and measurement protocol
(device-event, reset-outside, 5 warmup / 25 samples, median) and the
recorded latencies stay comparable with the historical baseline.
"""

from benchmark.test_FLA.test_fused_recurrent_gated_delta_rule import (  # noqa: F401
    test_perf_fused_recurrent_gated_delta_rule,
)
