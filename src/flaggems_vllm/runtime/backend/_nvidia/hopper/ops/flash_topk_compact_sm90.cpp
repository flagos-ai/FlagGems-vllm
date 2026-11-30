// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

#include <torch/extension.h>

void flash_topk_compact_sm90(
    const at::Tensor& scores, const at::Tensor& lengths, const at::Tensor& out);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("select", &flash_topk_compact_sm90);
}
