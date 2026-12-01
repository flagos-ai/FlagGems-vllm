// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.


#include <musa_runtime.h>
#include <mudnncxx/mudnn.h>

#include <cstddef>
#include <memory>

#include "_megagate_dsv32.h"
#include "_megagate_dsv4.h"
#include "_megagate_qwen2048.h"
#include "_megagate_qwen4096.h"

namespace {
using musa::dnn::Handle;
using musa::dnn::MatMul;
using musa::dnn::MemoryHandler;
using musa::dnn::Status;
using musa::dnn::Tensor;

enum class Route { Qwen2048, Qwen4096, DeepSeekV32, DeepSeekV4 };

struct Gate {
    Handle handle;
    MatMul projection;
    Tensor x;
    Tensor weight;
    Tensor logits;
    int tokens;
    Route route;
};

Status init_matrix(Tensor& tensor, int rows, int cols, Tensor::Type dtype) {
    const auto status = tensor.SetType(dtype);
    if (status != Status::SUCCESS) {
        return status;
    }
    return tensor.SetNdInfo({rows, cols}, {cols, 1});
}

Status bind(Gate& gate, void* stream, const void* x, const void* w, void* logits) {
    for (const auto status : {
             gate.handle.SetStream(reinterpret_cast<musaStream_t>(stream)),
             gate.x.SetAddr(x),
             gate.weight.SetAddr(w),
             gate.logits.SetAddr(logits),
         }) {
        if (status != Status::SUCCESS) {
            return status;
        }
    }
    return Status::SUCCESS;
}

int route(Gate& gate, musaStream_t stream, const void* logits, const float* bias,
          float* weights, void* ids) {
    const auto bf16 = static_cast<const std::uint16_t*>(logits);
    auto* ids32 = static_cast<std::int32_t*>(ids);
    const int tokens = gate.tokens;
    switch (gate.route) {
        case Route::Qwen2048:
            megagate_qwen2048::route<8, true><<<(tokens + 7) / 8, 256, 0, stream>>>(
                bf16, weights, ids32, tokens);
            break;
        case Route::Qwen4096:
            megagate_qwen4096::route<4><<<(tokens + 3) / 4, 128, 0, stream>>>(
                bf16, weights, ids32, tokens);
            break;
        case Route::DeepSeekV32:
            megagate_dsv32::route_large<4, 0><<<(tokens + 3) / 4, 128, 0, stream>>>(
                logits, bias, weights, ids32, tokens);
            break;
        case Route::DeepSeekV4:
            megagate_dsv4::route<4, true><<<(tokens + 3) / 4, 128, 0, stream>>>(
                static_cast<const float*>(logits), bias, weights,
                static_cast<std::int64_t*>(ids), tokens);
            break;
    }
    return musaPeekAtLastError();
}
}  // namespace

extern "C" void* megagate_create(int tokens, int hidden, int experts, int routing) noexcept {
    try {
        auto gate = std::make_unique<Gate>();
        gate->tokens = tokens;
        gate->route = static_cast<Route>(routing);
        const auto in_type = Tensor::Type::BFLOAT16;
        const auto logits_type = gate->route == Route::DeepSeekV4 ? Tensor::Type::FLOAT : in_type;
        for (const auto status : {
                 gate->projection.SetComputeMode(MatMul::ComputeMode::TENSOR),
                 gate->projection.SetTranspose(false, true),
                 gate->projection.SetAlpha(1.0),
                 gate->projection.SetBeta(0.0),
                 gate->projection.SetGamma(1.0),
                 init_matrix(gate->x, tokens, hidden, in_type),
                 init_matrix(gate->weight, experts, hidden, in_type),
                 init_matrix(gate->logits, tokens, experts, logits_type),
             }) {
            if (status != Status::SUCCESS) {
                return nullptr;
            }
        }
        return gate.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void megagate_destroy(void* state) noexcept {
    delete static_cast<Gate*>(state);
}

extern "C" int megagate_workspace(void* state, void* stream, const void* x, const void* w,
                                  void* logits, size_t* bytes) noexcept {
    auto& gate = *static_cast<Gate*>(state);
    try {
        const auto status = bind(gate, stream, x, w, logits);
        if (status != Status::SUCCESS) {
            return static_cast<int>(status);
        }
        return static_cast<int>(gate.projection.GetWorkspaceSize(
            gate.handle, *bytes, gate.logits, gate.x, gate.weight));
    } catch (...) {
        return static_cast<int>(Status::INTERNAL_ERROR);
    }
}

extern "C" int megagate_launch(void* state, void* stream, const void* x, const void* w,
                               const float* bias, void* logits, float* weights, void* ids,
                               void* scratch, size_t scratch_bytes) noexcept {
    auto& gate = *static_cast<Gate*>(state);
    try {
        auto status = bind(gate, stream, x, w, logits);
        if (status != Status::SUCCESS) {
            return static_cast<int>(status);
        }
        status = gate.projection.Run(
            gate.handle, gate.logits, gate.x, gate.weight,
            [scratch, scratch_bytes](size_t required) {
                return MemoryHandler(required <= scratch_bytes ? scratch : nullptr, [](void*) {});
            });
        if (status != Status::SUCCESS) {
            return static_cast<int>(status);
        }
        return route(gate, reinterpret_cast<musaStream_t>(stream), logits, bias, weights, ids);
    } catch (...) {
        return static_cast<int>(Status::INTERNAL_ERROR);
    }
}
