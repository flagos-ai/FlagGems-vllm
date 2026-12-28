# Model operators

The first directory names the model. Only `common/` is shared across models.

```text
models/
  common/ops/                   operators shared by multiple models
  minimax_m3/
    common/ops/                 MiniMax M3 operators shared across devices
    thead/ops/                  T-Head overrides
    ascend/ops/                 Ascend overrides
    metax/ops/                  MetaX overrides
    hygon/ops/                  Hygon overrides
    mthreads/ops/               Moore Threads overrides
```

## How imports select an implementation

Importing `flaggems_vllm.models.minimax_m3` loads its `common.ops` package and
selects one vendor package using `runtime.device.vendor_name`. The model exports
the names listed in each package's `__all__`. A vendor function replaces the
shared function of the same name within this model. Other shared functions
remain available. Vendors without a matching branch use the shared package.

## Adding an operator

1. Add the implementation under `minimax_m3/common/ops/` or under the relevant
   vendor's `ops/` directory. For code shared across models, import it explicitly
   from `flaggems_vllm.models.common.ops`.
2. Import the function in the corresponding `ops/__init__.py` and include its
   name in `__all__`. Use the same public name for a vendor override.
3. Callers import the function directly from `flaggems_vllm.models.minimax_m3`.
   For example, a future `index_topk` would use
   `from flaggems_vllm.models.minimax_m3 import index_topk`.

These packages reserve locations for future implementations. Importing
`flaggems_vllm.models` does not load models or change existing operator
registrations. Existing implementations and their tests remain in place.

Put new model tests under `tests/test_models/<model>/` and new performance
tests under `benchmark/test_models/<model>/`. Add backend packages as needed.
