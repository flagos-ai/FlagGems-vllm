# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the normal cache module's environment selection."""

from pathlib import Path

import pytest

from flaggems_vllm.utils.code_cache import cache_dir_path


@pytest.fixture(autouse=True)
def reset_cache_selection():
    cache_dir_path.cache_clear()
    yield
    cache_dir_path.cache_clear()


@pytest.mark.parametrize(
    "fgv,fg,expected",
    [
        ("/tmp/fgv", "/tmp/fg", Path("/tmp/fgv")),
        ("/tmp/fgv", None, Path("/tmp/fgv")),
        ("/tmp/fgv", "", Path("/tmp/fgv")),
        (None, "/tmp/fg", Path("/tmp/fg")),
        ("", "/tmp/fg", Path("/tmp/fg")),
        (None, None, Path.home() / ".flagdnn"),
        ("", None, Path.home() / ".flagdnn"),
        (None, "", Path.home() / ".flagdnn"),
        ("", "", Path.home() / ".flagdnn"),
    ],
)
def test_independent_cache_precedence(monkeypatch, fgv, fg, expected):
    for key, value in (("FLAGGEMS_VLLM_CACHE_DIR", fgv), ("FLAGGEMS_CACHE_DIR", fg)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    assert cache_dir_path() == expected


def test_first_access_caches_root_until_cleared(monkeypatch):
    monkeypatch.delenv("FLAGGEMS_VLLM_CACHE_DIR", raising=False)
    monkeypatch.setenv("FLAGGEMS_CACHE_DIR", "/tmp/fg")
    assert cache_dir_path() == Path("/tmp/fg")
    monkeypatch.setenv("FLAGGEMS_VLLM_CACHE_DIR", "/tmp/fgv")
    assert cache_dir_path() == Path("/tmp/fg")
    cache_dir_path.cache_clear()
    assert cache_dir_path() == Path("/tmp/fgv")
