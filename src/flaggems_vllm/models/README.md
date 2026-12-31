# Model operators

`models/` groups operators by model. Both shared and model-specific operators
support backend overrides.

## Directory structure

Each model follows the layout shown under `minimax_m3/`.

```text
models/
├── __init__.py
├── common/                  # Operators shared across models
│   ├── __init__.py          # Backend selection and exports
│   ├── ops/                 # Default implementations
│   ├── ascend/ops/
│   ├── hygon/ops/
│   ├── metax/ops/
│   ├── mthreads/ops/
│   └── thead/ops/
├── qwen3_6/                 # Qwen3.6-27B and Qwen3.6-35B-A3B
├── glm5_2/                  # GLM-5.2
├── deepseek_v4/             # DeepSeek-V4-Flash and DeepSeek-V4-Pro
├── kimi_k3/                 # Kimi-K3
└── minimax_m3/              # MiniMax-M3
    ├── __init__.py          # Backend selection and exports
    ├── ops/                 # Default implementations for MiniMax M3
    ├── ascend/ops/
    ├── hygon/ops/
    ├── metax/ops/
    ├── mthreads/ops/
    └── thead/ops/
```

## How imports work

Import shared operators from `flaggems_vllm.models.common` and model-specific
operators from the model package.

```python
from flaggems_vllm.models.common import moe_align_block_size_small_fused
from flaggems_vllm.models.minimax_m3 import gather_nvfp4_index_k_fp8
```

Each package selects the backend using `runtime.device.vendor_name` at import
time. A backend export overrides the default of the same name. Other defaults
remain available. Importing directly from `models.common.ops` always selects
the shared default.

## Adding an operator

1. Use `<scope>/ops/` for defaults and `<scope>/<vendor>/ops/` for overrides.
   Set `<scope>` to `common` for shared operators or the model directory name
   for model-specific operators.
2. Import the function in the corresponding `ops/__init__.py` and add its name
   to `__all__`. Register new operators in `conf/operators.yaml`.
3. For an override, match the default implementation's filename, function name
   and signature.
4. Use the implementation filename without `.py` for `<file>` in both test
   paths. Mark both tests with the exported operator ID.

```text
tests/test_model_ops/<scope>/test_<file>.py
benchmark/test_model_ops/<scope>/test_<file>.py
```

## CI test selection

- Changes to a model-specific operator select the matching tests for that model.
- Changes to a model's exports select all tests for that model.
- Changes under `models/common/`, including backend overrides, select tests
  for all models.
