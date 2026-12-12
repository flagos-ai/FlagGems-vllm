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

"""Optional extension failures must not terminate independent accuracy tests."""

import signal
import subprocess
from types import SimpleNamespace

import pytest

from tools import vllm_reference


@pytest.fixture(autouse=True)
def clear_probe_cache():
    vllm_reference.load_vllm_custom_op.cache_clear()
    yield
    vllm_reference.load_vllm_custom_op.cache_clear()


@pytest.mark.parametrize("returncode", [1, -signal.SIGABRT])
def test_failed_probe_does_not_import_native_in_parent(monkeypatch, returncode):
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=returncode)
    )

    def unexpected_import(name):
        pytest.fail(f"unsafe parent import after failed probe: {name}")

    monkeypatch.setattr(vllm_reference.importlib, "import_module", unexpected_import)
    op, reason = vllm_reference.load_vllm_custom_op("top_k_per_row_decode")
    assert op is None
    assert str(returncode) in reason


def test_probe_timeout_does_not_import_native(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("probe", 60)

    monkeypatch.setattr(subprocess, "run", timeout)
    op, reason = vllm_reference.load_vllm_custom_op("top_k_per_row_decode")
    assert op is None
    assert "timed out" in reason


def test_successful_probe_loads_native_and_caches(monkeypatch):
    native = object()
    calls = []

    def probe(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", probe)
    torch = SimpleNamespace(
        ops=SimpleNamespace(_C=SimpleNamespace(top_k_per_row_decode=native))
    )
    monkeypatch.setattr(
        vllm_reference.importlib,
        "import_module",
        lambda name: torch if name == "torch" else object(),
    )
    assert vllm_reference.load_vllm_custom_op("top_k_per_row_decode") == (native, "")
    assert vllm_reference.load_vllm_custom_op("top_k_per_row_decode") == (native, "")
    assert len(calls) == 1


def test_real_aborting_extension_is_isolated(tmp_path, monkeypatch):
    # Exercise a real fatal native-style import in a child, not just a mock.
    (tmp_path / "torch.py").write_text("# Minimal dependency for the import probe\n")
    (tmp_path / "flaggems_vllm.py").write_text("")
    package = tmp_path / "vllm"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "_custom_ops.py").write_text("import os; os.abort()\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    op, reason = vllm_reference.load_vllm_custom_op("top_k_per_row_decode")
    assert op is None
    assert str(-signal.SIGABRT) in reason
