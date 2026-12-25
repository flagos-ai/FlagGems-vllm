# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flaggems_vllm.runtime.backend._hygon.mega.megagate import MegaGateContext, megagate


def create_megagate_context(*, profile: str = "dsv4_flash") -> MegaGateContext:
    """Create a Hygon MegaGate context for preparation before graph capture."""
    return MegaGateContext(profile=profile)


__all__ = ["MegaGateContext", "create_megagate_context", "megagate"]
