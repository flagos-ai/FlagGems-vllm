# DeepSeek-V4 dynamic Top-6

`flaggems_vllm.dsv4_topk(logits, bias, scale=1.0)` returns FP32 weights and
int32 expert IDs. The bias affects selection only. Normalization uses the raw
sqrt-softplus weights. The standalone API covers dynamic routing with bias,
while existing hashed and grouped routing entry points keep their own APIs.

FP32 contiguous inputs with 256 or 384 experts can use the MetaX and T-Head
specializations. Other inputs and platforms use the generic Triton implementation.
Correctness uses a Torch reference on every backend. The benchmark uses the
native vLLM operator when available, including the ROCm build on Hygon.
Without native vLLM, it reports operator latency without a vendor speedup.

## Ascend 910C

The prefix merge implementation uses the FlagTree Ascend DSA custom-op loader
and bitcode built with a compatible CANN 9.1 toolkit and FlagTree build. Build
with the same toolchain and headers used by the Triton backend.

```bash
ccec -O2 -x cce --cce-auto-sync=off --cce-aicore-only \
  --cce-generic-addrspace=off -mllvm -disable-llvm-optzns \
  --cce-aicore-arch=dav-c220-vec --cce-enable-print --cce-enable-sanitizer \
  -std=c++17 -I "$TEMPLATE_INCLUDE" -I "$ASCEND_CUSTOM_OPS/sort_ops" \
  -emit-llvm -c src/flaggems_vllm/runtime/backend/_ascend/ops/dsv4_topk_sort.cpp \
  -o dsv4_topk_sort.bc
llvm-link dsv4_topk_sort.bc "$ASCEND_CUSTOM_OPS/custom_ops.bc" -o dsv4_topk_linked.bc
export FLAGGEMS_DSV4_TOPK_ASCEND_BITCODE="$PWD/dsv4_topk_linked.bc"
```

`TEMPLATE_INCLUDE` is the BiShengIR Template/include directory, and
`ASCEND_CUSTOM_OPS` is the FlagTree wheel's Ascend custom_ops directory.
Set the bitcode path before starting the Python process. The public entry
uses the generic Triton path when the bitcode is absent. The CANN 9.0 setup used in the
operator experiments failed the custom-op IR validation.

## Validation

```bash
pytest tests/test_dsv4_topk.py
pytest benchmark/test_dsv4_topk.py
```
