# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Optional API contracts used by TLE kernels, without modifying the runtime."""

_SPARSE_MLA_PRIMITIVES = (
    "pipe",
    "gpu.alloc",
    "gpu.local_ptr",
    "gpu.copy",
    "gpu.warp_specialize",
)


def _has_gpu_apis(language, names):
    gpu = getattr(language, "gpu", None)
    return (
        gpu is not None
        and hasattr(gpu, "smem")
        and all(callable(getattr(gpu, name, None)) for name in names)
    )


def supports_topk_tle(language):
    return callable(getattr(language, "cumsum", None)) and _has_gpu_apis(
        language, ("alloc", "local_ptr")
    )


def supports_sparse_mla_tle(language):
    """Check that the active compiler can lower the sparse MLA TLE primitives."""
    if not callable(getattr(language, "pipe", None)) or not _has_gpu_apis(
        language, ("alloc", "local_ptr", "copy", "warp_specialize")
    ):
        return False

    try:
        import triton.experimental.tle as tle_api

        is_supported = getattr(tle_api, "is_tle_supported", None)
        if callable(is_supported):
            return is_supported(_SPARSE_MLA_PRIMITIVES)

        # Older FlagTree releases expose only the backend-specific registry.
        from triton.compiler.compiler import make_backend
        from triton.runtime.driver import driver

        target = driver.active.get_current_target()
        backend = type(make_backend(target)).__module__.split(".")[-2]
        supported = tle_api.get_supported_primitives(backend)
        return all(name in supported for name in _SPARSE_MLA_PRIMITIVES)
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError):
        return False
