# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import pytest

import flaggems_vllm
from flaggems_vllm import extensions


@pytest.mark.parametrize(
    "name",
    [
        "hy4_flash_engram_gate",
        "hy4_flash_engram_lookup_norm",
        "hy4_flash_engram_residual",
        "hy4_flash_gather_groups",
        "hy4_flash_write_pool",
        "hy4_flash_write_tails",
    ],
)
def test_hy4_flash_extension_dispatch(name):
    """Compatibility imports must route to the lazy extension dispatcher."""
    public = getattr(extensions, name)
    assert name in extensions.__all__
    assert getattr(flaggems_vllm, name) is public
    assert getattr(flaggems_vllm.ops, name) is public
    assert public.__flaggems_extension__ == name
    assert name in extensions.list_extensions()
    implementation = extensions.resolve(name, vendor="nvidia")
    assert implementation is getattr(extensions.ops, name)
    assert implementation.__module__ == f"flaggems_vllm.extensions.ops.{name}"
