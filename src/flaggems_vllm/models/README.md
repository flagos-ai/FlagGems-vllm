# Model operators

`models/` groups operators by model and supports both common implementations
and backend-specific overrides.

## Directory structure

Each model follows the layout shown under `minimax_m3/`.

```text
models/
├── __init__.py
├── common/ops/              # Operators shared across models
├── qwen3_6/                 # Qwen3.6-27B and Qwen3.6-35B-A3B
├── glm5_2/                  # GLM-5.2
├── deepseek_v4/             # DeepSeek-V4-Flash and DeepSeek-V4-Pro
├── kimi_k3/                 # Kimi-K3
└── minimax_m3/              # MiniMax-M3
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

Import operators shared across models directly from `models.common.ops`.

```python
from flaggems_vllm.models.common.ops import moe_align_block_size_small_fused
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
