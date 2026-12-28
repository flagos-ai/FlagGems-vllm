# Model operators

`models/` groups operators by model and supports both common implementations
and backend-specific overrides.

## Directory structure

```text
models/
├── __init__.py
├── common/ops/              # Operators shared across models
└── minimax_m3/
    ├── __init__.py          # Backend selection and operator exports
    ├── common/ops/          # Common implementations
    ├── ascend/ops/          # Ascend overrides
    ├── hygon/ops/           # Hygon overrides
    ├── metax/ops/           # MetaX overrides
    ├── mthreads/ops/        # MThreads overrides
    └── thead/ops/           # T-Head overrides
```

## How imports work

The model's `__init__.py` selects the backend using `runtime.device.vendor_name`.
Each operator uses the backend override if available and the common
implementation otherwise.

```python
from flaggems_vllm.models.minimax_m3 import gather_nvfp4_index_k_fp8
```

## Adding an operator

1. Add the implementation under the model's `common/ops/` or `<vendor>/ops/`.
2. Import the function in the corresponding `ops/__init__.py` and add its name
   to `__all__`.
3. For an override, match the common implementation's filename, function name
   and signature.
4. Add an accuracy test and a benchmark using the implementation's filename.

```text
tests/test_models/<model>/test_<op>.py
benchmark/test_models/<model>/test_<op>.py
```

## CI test selection

- Changes to an operator select the matching tests for that model.
- Changes to a model's exports select all tests for that model.
- Changes to code shared across models select tests for all models.
