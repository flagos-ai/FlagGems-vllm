# SPDX-License-Identifier: Apache-2.0
import pytest

from baseline import ple_gate as native_workload
from flaggems_vllm import ple_gate, vendor_name

from . import base
from .ple_gate_reference import ple_gate_original, vendor_native


def gate_inputs(shape, dtype, device):
    args, _ = native_workload.build_inputs({"shape": shape}, dtype, device)
    yield args


def vendor_gate_reference(key, query, value, kw, qw, cw, hc, eps):
    return ple_gate_original(key.flatten(1), value, query.flatten(1), kw, qw, cw, eps)


@pytest.mark.ple_gate
def test_ple_gate_perf():
    if vendor_name in ("ascend", "metax"):
        baseline_op = vendor_native(vendor_name) or vendor_gate_reference
    elif vendor_name in ("hygon", "mthreads", "thead"):
        baseline_op = vendor_native(vendor_name)
    elif vendor_name == "nvidia":
        baseline_op = native_workload.native()
    else:
        baseline_op = None
    base.GenericBenchmark(
        input_fn=gate_inputs,
        op_name=native_workload.OP_NAME,
        torch_op=baseline_op,
        gems_op=ple_gate,
        dtypes=native_workload.DTYPES,
    ).run()
