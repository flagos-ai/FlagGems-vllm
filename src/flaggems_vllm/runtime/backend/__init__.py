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

import ast
import functools
import importlib
import inspect
import os
from pathlib import Path

from ..common import vendors
from . import backend_utils
from .backend_utils import BackendEventBase

_BACKEND_PACKAGE = __name__


def _get_vendor_module_name(vendor_name):
    """Return the package-qualified module name for a vendor backend."""
    if not vendor_name:
        raise ValueError("vendor_name is required")
    vendor_module_name = vendor_name.rsplit(".", 1)[-1]
    if not vendor_module_name.startswith("_"):
        vendor_module_name = "_" + vendor_module_name
    return f"{_BACKEND_PACKAGE}.{vendor_module_name}"


class BackendState:
    """Singleton class to manage backend state variables."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.vendor_module = None
        self.device_name = None
        self.torch_device_object = None
        self.torch_device_fn_device = None
        self.tl_extra_backend_module = None
        self.ops_module = None
        self.deprecated_module = None
        self.heuristic_config_module = None
        self.vendor_extra_lib_imported = False
        self.device_fn_cache = {}
        self.customized_ops = None

    def is_available(self):
        return True

    def get_ops(self, vendor=None):
        """Provide a unified interface for the upper layer"""
        return get_customized_ops(vendor)


# Global singleton instance
_state = BackendState()

# Compatibility globals for older helpers that import these names directly.
vendor_module = None
device_name = None
torch_device_object = None
torch_device_fn_device = None
tl_extra_backend_module = None
ops_module = None
heuristic_config_module = None
customized_ops = None


class TritonVersionEvent(BackendEventBase):
    _instance = None
    has_version_spec = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, version=None):
        self.has_version_spec = False
        self.version = version if version is not None else self.get_version()
        self.dir = self.get_version_spec_dir()
        if self.dir and Path(self.dir).exists():
            self.module = self.get_version_spec_module()
            self.has_version_spec = True

    def is_available(self):
        return self.has_version_spec

    def get_version_spec_dir(self, path=None):
        dir_name = f"triton_{self.version}"
        backend_path = Path(path or _state.vendor_module.__path__[0])
        backend_path = backend_path.parent if backend_path.is_file() else backend_path
        excluded = ("ops", "deprecated")
        return {
            p.name: str(p)
            for p in backend_path.iterdir()
            if p.is_dir() and p.name not in excluded and not p.name.startswith("_")
        }.get(dir_name, None)

    def get_functions_from_module(self, module):
        return inspect.getmembers(module, inspect.isfunction) if module else []

    def get_version_spec_module(self):
        module_name = f"triton_{self.version}"
        return importlib.import_module(f"{_state.vendor_module.__name__}.{module_name}")

    def get_ops(self, *args, **kwargs):
        return self.get_version_ops()

    def get_version_ops(self):
        pass

    def get_version(self):
        try:
            import triton
        except ImportError:
            return None
        return triton.__version__


class BackendArchEvent(BackendEventBase):
    has_arch: bool = False
    _instance = None
    _initialized: bool = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, backend=None):
        if BackendArchEvent._initialized:
            return
        BackendArchEvent._initialized = True
        self.backend = backend
        self.error_msgs = []
        self.arch = self.get_arch()
        if self.has_arch:
            self.supported_archs = self._get_supported_archs()
            # current_arch_path is like
            # FlagGems-vllm/src/flaggems_vllm/runtime/backend/_nvidia/hopper
            self.current_arch_path = self.supported_archs.get(self.arch)
            self.arch_module = self.get_arch_module()
            self.autotune_configs = self.get_autotune_configs()
            self.heuristics_configs = self.get_heuristics_configs()

    def is_available(self):
        return self.has_arch

    def get_functions_from_module(self, module):
        return inspect.getmembers(module, inspect.isfunction) if module else []

    def get_heuristics_configs(self):
        try:
            heuristic_module = self.arch_module
        except Exception:  # noqa E722
            module_name = (
                f"{_state.vendor_module.__name__}.{self.arch}."
                "heuristics_config_utils"
            )
            heuristic_module = importlib.import_module(module_name)
        return getattr(heuristic_module, "HEURISTICS_CONFIGS", None)

    def get_autotune_configs(self):
        path = self.current_arch_path
        return backend_utils.get_tune_config(file_path=path)

    def get_arch(self, device=0):
        if not hasattr(_state.vendor_module, "ARCH_MAP"):
            return
        arch_map = _state.vendor_module.ARCH_MAP
        arch_detector = getattr(_state.vendor_module, "get_arch_key", None)
        if arch_detector is not None:
            arch_key = arch_detector(_state.torch_device_object, device)
            if arch_key in arch_map:
                self.has_arch = True
                return arch_map[arch_key]
            return
        arch_string = os.environ.get("ARCH", "")
        arch_string_num = arch_string.split("_")[-1][0] if arch_string else arch_string
        if not arch_string_num:
            try:
                if not _state.torch_device_object.is_available():
                    return False
                props = _state.torch_device_object.get_device_properties(device)
                arch_string_num = str(props.major)
            except Exception:
                self.has_arch = False
        if arch_string_num not in arch_map:
            print(
                f"[INFO] : FlagGems Unsupported GPU arch {arch_string} specialization"
            )
        else:
            self.has_arch = True
            return arch_map[arch_string_num]

    def _get_supported_archs(self, path=None):
        path = Path(path or _state.vendor_module.__path__[0])
        path = path.parent if path.is_file() else path
        excluded = ("ops", "deprecated")
        return {
            p.name: str(p)
            for p in path.iterdir()
            if p.is_dir() and p.name not in excluded and not p.name.startswith("_")
        }

    def get_supported_archs(self):
        return list(self.supported_archs.keys())

    def get_arch_module(self):
        """Load backend.<arch>"""
        module_name = f"{_state.vendor_module.__name__}.{self.arch}"
        return importlib.import_module(module_name)

    def get_ops(self, *args, **kwargs):
        """Provide a unified interface for the upper layer"""
        return self.get_arch_ops()

    def get_arch_ops(self):
        arch_specialized_ops = []
        ops_module = getattr(self.arch_module, "ops", None)
        module_name = f"{self.arch_module.__name__}.ops"
        try:
            if ops_module is None:
                ops_module = importlib.import_module(module_name)
        except Exception:
            try:
                ops_module = importlib.import_module(module_name)
                arch_specialized_ops.extend(self.get_functions_from_module(ops_module))
            except Exception as err_msg:
                self.error_msgs.append(err_msg)

        if ops_module is not None:
            arch_specialized_ops.extend(self.get_functions_from_module(ops_module))

        return arch_specialized_ops


class _OpImplementation:
    def __init__(self, implementation):
        self.implementation = implementation


def register_op_wrapper(wrapper, default_impl):
    """Preserve a public wrapper while the registrar replaces its implementation.

    Call once in the shared operator module, after defining the wrapper. The
    returned slot starts with the generic implementation. Vendor, architecture,
    and compiler overrides keep using the public operator name.
    """
    if hasattr(wrapper, "_flaggems_op_impl"):
        raise ValueError(f"Operator wrapper already registered: {wrapper.__name__}")
    slot = _OpImplementation(default_impl)
    wrapper._flaggems_op_impl = slot
    return slot


class SpecOpRegistrar:
    def __init__(self, registry, vendor=None):
        self._globals = registry
        self.vendor = vendor

    def apply(self, vendor=None):
        vendor = vendor or self.vendor
        spec_events = self._get_specific_events()
        for event in spec_events:
            if not event.is_available():
                continue
            operators = event.get_ops(vendor)
            for fn_name, fn in operators:
                current = self._globals.get(fn_name)
                slot = getattr(current, "_flaggems_op_impl", None)
                if isinstance(slot, _OpImplementation):
                    # Re-exporting the public wrapper must not bind it as its
                    # own implementation and recurse through the custom op.
                    if fn is not current:
                        slot.implementation = fn
                else:
                    self._globals[fn_name] = fn

    def _get_specific_events(self):
        return (_state, BackendArchEvent(), TritonVersionEvent())


def _import_module_safe(module_name, vendor_name, module_type):
    """Helper to import a module with proper error handling."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        print(
            f"[Note] No specialized {module_type} operators were found for "
            f"the {vendor_name}, generic {module_type} operators will be used "
            "by default."
        )
    except Exception as e:
        raise RuntimeError(f"Failed to import vendor extra lib: {e}")


def import_vendor_extra_lib(vendor_name=None):
    if _state.vendor_extra_lib_imported:
        return
    vendor_module_name = (
        _state.vendor_module.__name__
        if vendor_name is None and _state.vendor_module is not None
        else _get_vendor_module_name(vendor_name)
    )
    _state.ops_module = _import_module_safe(
        f"{vendor_module_name}.ops", vendor_name, "common"
    )
    _state.deprecated_module = _import_module_safe(
        f"{vendor_module_name}.deprecated", vendor_name, "deprecated"
    )
    _state.vendor_extra_lib_imported = True


def get_codegen_result(code, result_key):
    parsed_ast = ast.parse(code)
    compiled_code = compile(parsed_ast, filename="<ast>", mode="exec")
    try:
        exec(compiled_code, globals())
    except Exception as e:
        raise e
    return globals()[result_key]


@functools.lru_cache(maxsize=32)
def gen_torch_tensor_attr_res(tensor, attr_name):
    _state.device_name = _state.device_name or get_vendor_info().device_name
    code = f"""
import torch
res = {tensor}.{attr_name}
    """
    return get_codegen_result(code, "res")


def set_tl_extra_backend_module(vendor_name=None):
    global device_name, tl_extra_backend_module
    vendor_info = get_vendor_info(vendor_name)
    _state.device_name = _state.device_name or vendor_info.device_name
    device_name = _state.device_name
    extra_name = vendor_info.triton_extra_name or _state.device_name
    module_str = f"triton.language.extra.{extra_name}.libdevice"
    _state.tl_extra_backend_module = importlib.import_module(module_str)
    tl_extra_backend_module = _state.tl_extra_backend_module


def get_tl_extra_backend_module():
    return _state.tl_extra_backend_module


def set_torch_backend_device_fn(vendor_name=None):
    global device_name, torch_device_fn_device
    _state.device_name = _state.device_name or get_vendor_info(vendor_name).device_name
    device_name = _state.device_name
    module_str = f"torch.backends.{_state.device_name}"
    if _state.device_name in ("musa", "aipu", "npu", "txda", "ptpu", "gcu", "lpu"):
        _state.torch_device_fn_device = None
    else:
        _state.torch_device_fn_device = importlib.import_module(module_str)
    torch_device_fn_device = _state.torch_device_fn_device


def get_torch_backend_device_fn():
    return _state.torch_device_fn_device


def gen_torch_device_object(vendor_name=None):
    global device_name, torch_device_object
    if _state.torch_device_object is not None:
        return _state.torch_device_object
    _state.device_name = _state.device_name or get_vendor_info(vendor_name).device_name
    device_name = _state.device_name
    code = f"""
import torch
fn = torch.{_state.device_name}
"""
    _state.torch_device_object = get_codegen_result(code, "fn")
    torch_device_object = _state.torch_device_object

    # SPACEMIT CPU backend needs special device guard handling
    if vendor_name == "spacemit":
        backends_module = importlib.import_module(
            "flaggems_vllm.runtime.backend._spacemit"
        )
        setattr(
            _state.torch_device_object,
            "_DeviceGuard",
            getattr(backends_module, "_DeviceGuard"),
        )
        setattr(
            _state.torch_device_object,
            "device",
            getattr(backends_module, "_DeviceWrapper"),
        )
        # Override current_device to return integer 0 for kernel cache indexing
        setattr(_state.torch_device_object, "current_device", lambda: 0)

    return _state.torch_device_object


def get_vendor_module(vendor_name, query=False):
    if not query and _state.vendor_module is not None:
        return _state.vendor_module

    module_name = _get_vendor_module_name(vendor_name)
    if query:
        # The query path returns the requested vendor module directly.
        return importlib.import_module(module_name)

    global vendor_module
    _state.vendor_module = importlib.import_module(module_name)
    vendor_module = _state.vendor_module
    return _state.vendor_module


def get_vendor_info(vendor_name=None, query=False):
    if query:
        return get_vendor_module(vendor_name, query).vendor_info
    get_vendor_module(vendor_name)
    return _state.vendor_module.vendor_info


def get_vendor_infos():
    infos = []
    for vendor_name in vendors.get_all_vendors():
        try:
            infos.append(get_vendor_info(f"_{vendor_name}", query=True))
        except Exception:
            continue

    return infos


def get_customized_ops(vendor_name=None):
    global ops_module, customized_ops
    import_vendor_extra_lib(vendor_name)
    if _state.customized_ops is not None:
        return _state.customized_ops
    _state.customized_ops = []
    if _state.ops_module is not None:
        ops = inspect.getmembers(_state.ops_module, inspect.isfunction)
        _state.customized_ops += ops
    if _state.deprecated_module is not None:
        deprecated_ops = inspect.getmembers(
            _state.deprecated_module, inspect.isfunction
        )
        _state.customized_ops += deprecated_ops
    ops_module = _state.ops_module
    customized_ops = _state.customized_ops
    return _state.customized_ops


def get_ops(vendor_name=None):
    """Provide a unified interface for the upper layer"""
    return get_customized_ops(vendor_name)


def get_unused_ops(vendor_name=None):
    global vendor_module  # noqa: F824
    get_vendor_module(vendor_name)
    return list(getattr(_state.vendor_module, "CUSTOMIZED_UNUSED_OPS", ()))


def get_current_device_extend_op(vendor_name=None):
    return get_customized_ops(vendor_name)


def get_curent_device_unused_op(vendor_name=None):
    return get_unused_ops(vendor_name)


def get_heuristic_config(vendor_name=None):
    global heuristic_config_module
    config_name = "heuristics_config_utils"
    vendor_name = vendor_name or "nvidia"
    mod_name = f"{_get_vendor_module_name(vendor_name)}.{config_name}"
    _state.heuristic_config_module = importlib.import_module(mod_name)
    heuristic_config_module = _state.heuristic_config_module
    return getattr(_state.heuristic_config_module, "HEURISTICS_CONFIGS", None)


def get_tune_config(vendor_name=None):
    global vendor_module  # noqa: F824
    get_vendor_module(vendor_name)
    return backend_utils.get_tune_config(vendor_name)


def get_expand_config(op_name=None, file_path=None):
    return backend_utils.get_expand_config(op_name=op_name, file_path=file_path)


def get_backend_state() -> BackendState:
    """Get the global BackendState singleton instance."""
    return _state


__all__ = ["*"]
